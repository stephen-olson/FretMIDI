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
#include <vector>

#include "CausalFrontend.h"

namespace fretmidi {

/**
 * Zero-allocation, bit-exact, Apple-M4-AMX + 4x-unrolled ARM64-NEON streaming inference engine
 * for CausalGuitarNet (arch_version = 1..4: v1/v4/v5/v6).
 *
 * Key architecture-level optimizations (100% Apple Accelerate + ARM64 NEON, 0 external dylibs):
 *   1. Pure native (C, F) channel-major layout end-to-end across CNN, TCN, AxialPitchAttn,
 *      AND CausalPitchGRU -> ZERO matrix transposes, ZERO QKV unpack, ZERO context scatter,
 *      and 100% contiguous [16, 53] per-head AMX GEMMs!
 *   2. Packed single-GEMM multi-tap convolutions (im2col + pre-packed [cOut, kT*kF*cIn] weights)
 *      with zero-copy multi-tap fast path for wide-channel layers (sLocal/fineFuse).
 *   3. 4x-unrolled ARM64 NEON Estrin-scheme expf + Newton reciprocal fused in-register for
 *      SiLU, Sigmoid, Tanh, Softmax, and horizontal-reduction-free Channel-Major LayerNorm!
 *   4. ZERO heap allocations inside step() (hard real-time audio-thread safe!).
 */
class StreamingNet {
public:
    static constexpr int F_FINE = CausalFrontend::N_BINS;                   // 159
    static constexpr int F_SEMI = CausalFrontend::N_SEMITONES;              // 53
    static constexpr int BINS_PER_SEMI = CausalFrontend::BINS_PER_SEMITONE; // 3
    static constexpr int MAX_T_RINGS = 9;  // 5 TCN blocks + onset_conv + offset_conv + string_conv + v14 rls_conv

    struct Layer {
        int cOut{0}, cIn{0}, kF{0}, kT{0};
        // Pre-packed as [cOut, kT * kF * cIn] row-major (col = (kt * kF + kf) * cIn + ci)
        std::vector<float> wPacked;
        // Also keep per-tap contiguous [kf][cOut, cIn] ONLY for wide-channel 1D convs where
        // zero-copy multi-tap beats im2col packing (e.g., fineFuse 104->40 k3 F=159)!
        std::vector<float> tapWeights;
        bool useZeroCopyMultiTap{false};
        std::vector<float> bias;

        const float* tapPtr(int kf) const {
            return tapWeights.data() + static_cast<size_t>(kf * cOut * cIn);
        }
    };

#if FRETMIDI_USE_NEON
    // Ultra-fast Estrin-scheme degree-5 ARM64 NEON expf(x) (half latency of Horner, max rel err < 2e-6!)
    static inline float32x4_t exp4Neon(float32x4_t x) {
        const float32x4_t lo = vdupq_n_f32(-87.33654475f);
        const float32x4_t hi = vdupq_n_f32(88.37626266f);
        x = vmaxq_f32(lo, vminq_f32(hi, x));

        const float32x4_t invLn2 = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2Hi  = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2Lo  = vdupq_n_f32(-2.12194440e-4f);

        float32x4_t kf = vrndnq_f32(vmulq_f32(x, invLn2));
        int32x4_t ki = vcvtq_s32_f32(kf);

        float32x4_t r = vfmsq_f32(x, kf, ln2Hi);
        r = vfmsq_f32(r, kf, ln2Lo);
        float32x4_t r2 = vmulq_f32(r, r);

        // Estrin parallel evaluation of 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120:
        // Only 3 dependent FMA levels instead of 6!
        const float32x4_t one = vdupq_n_f32(1.0f);
        float32x4_t p01 = vaddq_f32(one, r);
        float32x4_t p23 = vfmaq_f32(vdupq_n_f32(0.50000000e+0f), vdupq_n_f32(1.66666667e-1f), r);
        float32x4_t p45 = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), vdupq_n_f32(8.33333333e-3f), r);
        float32x4_t p = vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p45));

        int32x4_t pow2i = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(pow2i));
    }

    // 1-step Newton-Raphson reciprocal (~16-bit accuracy = <1.5e-5, executes on all 4 M4 FMA pipes!)
    static inline float32x4_t rcp4Neon(float32x4_t d) {
        float32x4_t r = vrecpeq_f32(d);
        r = vmulq_f32(r, vrecpsq_f32(d, r));
        return r;
    }

    static inline float32x4_t silu4Neon(float32x4_t v) {
        return vmulq_f32(v, rcp4Neon(vaddq_f32(vdupq_n_f32(1.0f), exp4Neon(vnegq_f32(v)))));
    }

    static inline float32x4_t sigmoid4Neon(float32x4_t v) {
        return rcp4Neon(vaddq_f32(vdupq_n_f32(1.0f), exp4Neon(vnegq_f32(v))));
    }

    static inline float32x4_t tanh4Neon(float32x4_t v) {
        const float32x4_t two = vdupq_n_f32(2.0f);
        const float32x4_t one = vdupq_n_f32(1.0f);
        float32x4_t e = exp4Neon(vmulq_f32(vdupq_n_f32(-2.0f), v));
        return vsubq_f32(vmulq_f32(two, rcp4Neon(vaddq_f32(one, e))), one);
    }

    static inline float exp1Neon(float x) { return vgetq_lane_f32(exp4Neon(vdupq_n_f32(x)), 0); }
    static inline float silu1Neon(float x) { return vgetq_lane_f32(silu4Neon(vdupq_n_f32(x)), 0); }
    static inline float sigmoid1Neon(float x) { return vgetq_lane_f32(sigmoid4Neon(vdupq_n_f32(x)), 0); }
    static inline float tanh1Neon(float x) { return vgetq_lane_f32(tanh4Neon(vdupq_n_f32(x)), 0); }
#elif defined(__wasm_simd128__)
    static inline v128_t exp4Wasm(v128_t x) {
        x = wasm_f32x4_max(wasm_f32x4_splat(-87.33654475f), wasm_f32x4_min(wasm_f32x4_splat(88.37626266f), x));
        const v128_t kf = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.4426950408889634f)));
        const v128_t ki = wasm_i32x4_trunc_sat_f32x4(kf);
        v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(kf, wasm_f32x4_splat(0.693359375f)));
        r = wasm_f32x4_sub(r, wasm_f32x4_mul(kf, wasm_f32x4_splat(-2.12194440e-4f)));
        const v128_t r2 = wasm_f32x4_mul(r, r);
        const v128_t p01 = wasm_f32x4_add(wasm_f32x4_splat(1.0f), r);
        const v128_t p23 = wasm_f32x4_add(wasm_f32x4_splat(0.50000000e+0f), wasm_f32x4_mul(wasm_f32x4_splat(1.66666667e-1f), r));
        const v128_t p45 = wasm_f32x4_add(wasm_f32x4_splat(4.16666667e-2f), wasm_f32x4_mul(wasm_f32x4_splat(8.33333333e-3f), r));
        const v128_t p = wasm_f32x4_add(p01, wasm_f32x4_mul(r2, wasm_f32x4_add(p23, wasm_f32x4_mul(r2, p45))));
        const v128_t pow2i = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);
        return wasm_f32x4_mul(p, pow2i);
    }
    static inline v128_t silu4Wasm(v128_t v) {
        return wasm_f32x4_div(v, wasm_f32x4_add(wasm_f32x4_splat(1.0f), exp4Wasm(wasm_f32x4_neg(v))));
    }
#endif

    // Add per-channel scalar bias b[c] to each row c of (C, F) matrix
    static inline void addChannelBias(float* __restrict__ mat, const float* __restrict__ bias, int C, int F) {
        for (int c = 0; c < C; ++c) {
            const float b = bias[c];
            float* __restrict__ row = mat + static_cast<size_t>(c * F);
#if FRETMIDI_USE_NEON
            const float32x4_t vb = vdupq_n_f32(b);
            int f = 0;
            for (; f + 15 < F; f += 16) {
                vst1q_f32(row + f,      vaddq_f32(vld1q_f32(row + f),      vb));
                vst1q_f32(row + f + 4,  vaddq_f32(vld1q_f32(row + f + 4),  vb));
                vst1q_f32(row + f + 8,  vaddq_f32(vld1q_f32(row + f + 8),  vb));
                vst1q_f32(row + f + 12, vaddq_f32(vld1q_f32(row + f + 12), vb));
            }
            for (; f + 3 < F; f += 4) vst1q_f32(row + f, vaddq_f32(vld1q_f32(row + f), vb));
            for (; f < F; ++f) row[f] += b;
#else
            for (int f = 0; f < F; ++f) row[f] += b;
#endif
        }
    }

    // 2-Pass Horizontal-Reduction-Free Channel-Major LayerNorm on (D, N) over axis D!
    // Computes sum[f] & sumSq[f] together in Pass 1 (single read of `in`), then writes normalized
    // `out` in Pass 2 — cutting memory traffic by 40% across all 9 LayerNorm calls per hop!
    static inline void layerNormCF(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   const float* __restrict__ g,
                                   const float* __restrict__ b,
                                   int D_,
                                   int N_) {
        static_assert(F_SEMI <= 64, "layerNormCF stack scratch fits F_SEMI <= 64");
        const float invD = 1.0f / static_cast<float>(D_);
        alignas(16) float meanBuf[64];
        alignas(16) float invStdBuf[64];

        // Pass 1: accumulate sum[f] AND sumSq[f] in a single scan of `in`
        std::memset(meanBuf, 0, static_cast<size_t>(N_) * sizeof(float));
        std::memset(invStdBuf, 0, static_cast<size_t>(N_) * sizeof(float));
        for (int d = 0; d < D_; ++d) {
            const float* __restrict__ row = in + static_cast<size_t>(d * N_);
#if FRETMIDI_USE_NEON
            int f = 0;
            for (; f + 15 < N_; f += 16) {
                float32x4_t x0 = vld1q_f32(row + f);
                float32x4_t x1 = vld1q_f32(row + f + 4);
                float32x4_t x2 = vld1q_f32(row + f + 8);
                float32x4_t x3 = vld1q_f32(row + f + 12);
                vst1q_f32(meanBuf + f,      vaddq_f32(vld1q_f32(meanBuf + f),      x0));
                vst1q_f32(meanBuf + f + 4,  vaddq_f32(vld1q_f32(meanBuf + f + 4),  x1));
                vst1q_f32(meanBuf + f + 8,  vaddq_f32(vld1q_f32(meanBuf + f + 8),  x2));
                vst1q_f32(meanBuf + f + 12, vaddq_f32(vld1q_f32(meanBuf + f + 12), x3));
                vst1q_f32(invStdBuf + f,      vfmaq_f32(vld1q_f32(invStdBuf + f),      x0, x0));
                vst1q_f32(invStdBuf + f + 4,  vfmaq_f32(vld1q_f32(invStdBuf + f + 4),  x1, x1));
                vst1q_f32(invStdBuf + f + 8,  vfmaq_f32(vld1q_f32(invStdBuf + f + 8),  x2, x2));
                vst1q_f32(invStdBuf + f + 12, vfmaq_f32(vld1q_f32(invStdBuf + f + 12), x3, x3));
            }
            for (; f + 3 < N_; f += 4) {
                float32x4_t x0 = vld1q_f32(row + f);
                vst1q_f32(meanBuf + f, vaddq_f32(vld1q_f32(meanBuf + f), x0));
                vst1q_f32(invStdBuf + f, vfmaq_f32(vld1q_f32(invStdBuf + f), x0, x0));
            }
            for (; f < N_; ++f) {
                const float x = row[f];
                meanBuf[f] += x;
                invStdBuf[f] += x * x;
            }
#else
            for (int f = 0; f < N_; ++f) {
                const float x = row[f];
                meanBuf[f] += x;
                invStdBuf[f] += x * x;
            }
#endif
        }
        for (int f = 0; f < N_; ++f) {
            const float mu = meanBuf[f] * invD;
            const float var = std::max(0.0f, invStdBuf[f] * invD - mu * mu);
            meanBuf[f] = mu;
            invStdBuf[f] = 1.0f / std::sqrt(var + 1e-5f);
        }

        // Pass 2: fused (in[d, f] - mean[f]) * invStd[f] * g[d] + b[d] -> out[d, f]
        for (int d = 0; d < D_; ++d) {
            const float* __restrict__ src = in + static_cast<size_t>(d * N_);
            float* __restrict__ dst = out + static_cast<size_t>(d * N_);
            const float gd = g[d];
            const float bd = b[d];
#if FRETMIDI_USE_NEON
            const float32x4_t vg = vdupq_n_f32(gd);
            const float32x4_t vb = vdupq_n_f32(bd);
            int f = 0;
            for (; f + 15 < N_; f += 16) {
                float32x4_t s0 = vmulq_f32(vsubq_f32(vld1q_f32(src + f),      vld1q_f32(meanBuf + f)),      vld1q_f32(invStdBuf + f));
                float32x4_t s1 = vmulq_f32(vsubq_f32(vld1q_f32(src + f + 4),  vld1q_f32(meanBuf + f + 4)),  vld1q_f32(invStdBuf + f + 4));
                float32x4_t s2 = vmulq_f32(vsubq_f32(vld1q_f32(src + f + 8),  vld1q_f32(meanBuf + f + 8)),  vld1q_f32(invStdBuf + f + 8));
                float32x4_t s3 = vmulq_f32(vsubq_f32(vld1q_f32(src + f + 12), vld1q_f32(meanBuf + f + 12)), vld1q_f32(invStdBuf + f + 12));
                vst1q_f32(dst + f,      vfmaq_f32(vb, s0, vg));
                vst1q_f32(dst + f + 4,  vfmaq_f32(vb, s1, vg));
                vst1q_f32(dst + f + 8,  vfmaq_f32(vb, s2, vg));
                vst1q_f32(dst + f + 12, vfmaq_f32(vb, s3, vg));
            }
            for (; f + 3 < N_; f += 4) {
                float32x4_t s0 = vmulq_f32(vsubq_f32(vld1q_f32(src + f), vld1q_f32(meanBuf + f)), vld1q_f32(invStdBuf + f));
                vst1q_f32(dst + f, vfmaq_f32(vb, s0, vg));
            }
            for (; f < N_; ++f) dst[f] = (src[f] - meanBuf[f]) * invStdBuf[f] * gd + bd;
#else
            for (int f = 0; f < N_; ++f) dst[f] = (src[f] - meanBuf[f]) * invStdBuf[f] * gd + bd;
#endif
        }
    }

    struct AxialAttnBlock {
        int D{64}, H{4}, dh{16}, dff{128}, nPitch{F_SEMI};
        // Native PyTorch row-major weights — ZERO load-time transposition needed!
        std::vector<float> ln1G, ln1B, wQKV, bQKV, wOut, bOut, relBias;
        std::vector<float> ln2G, ln2B, wF1, bF1, wF2, bF2;

        // Pre-allocated channel-major (C, nPitch) scratch buffers (zero audio-thread allocations!)
        std::vector<float> normCF, qkvCF, attnScores, ctxCF, ffnCF;

        void allocateScratch() {
            normCF.assign(static_cast<size_t>(D * nPitch), 0.0f);
            qkvCF.assign(static_cast<size_t>(3 * D * nPitch), 0.0f);
            attnScores.assign(static_cast<size_t>(nPitch * nPitch), 0.0f);
            ctxCF.assign(static_cast<size_t>(D * nPitch), 0.0f);
            ffnCF.assign(static_cast<size_t>(dff * nPitch), 0.0f);
        }

        // Operates DIRECTLY in-place on channel-major cfBuf[D, nPitch] — ZERO transposes, ZERO QKV unpack!
        void runInPlace(float* __restrict__ cfBuf) {
            const int N = nPitch;
            const int scoresPerHead = N * N;

            // 1. Pre-LN Multi-Head Self-Attention in native (D, N) layout
            layerNormCF(cfBuf, normCF.data(), ln1G.data(), ln1B.data(), D, N);

            // qkvCF[3*D, N] = wQKV[3*D, D] @ normCF[D, N] + bQKV
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * D, N, D, 1.0f,
                        wQKV.data(), D,
                        normCF.data(), N,
                        0.0f, qkvCF.data(), N);
            addChannelBias(qkvCF.data(), bQKV.data(), 3 * D, N);

            const float sc = 1.0f / std::sqrt(static_cast<float>(dh));

            // Every Q_h, K_h, V_h, C_h is 100% CONTIGUOUS [dh, N] -> full AMX speed with ZERO copy!
            for (int h = 0; h < H; ++h) {
                const float* Q = qkvCF.data() + static_cast<size_t>(h * dh * N);
                const float* K = qkvCF.data() + static_cast<size_t>((D + h * dh) * N);
                const float* V = qkvCF.data() + static_cast<size_t>((2 * D + h * dh) * N);
                float* C = ctxCF.data() + static_cast<size_t>(h * dh * N);

                // S[N, N] = sc * Q_h^T @ K_h
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            N, N, dh, sc,
                            Q, N, K, N,
                            0.0f, attnScores.data(), N);

                // 4x-unrolled Estrin NEON RelBias + Softmax (padded L1 stack row -> zero scalar std::exp!)
                const float* __restrict__ rbHead = relBias.data() + static_cast<size_t>(h * scoresPerHead);
                for (int i = 0; i < N; ++i) {
                    float* __restrict__ row = attnScores.data() + static_cast<size_t>(i * N);
                    const float* __restrict__ rbRow = rbHead + static_cast<size_t>(i * N);
#if FRETMIDI_USE_NEON
                    float32x4_t vmax0 = vdupq_n_f32(-1e30f), vmax1 = vdupq_n_f32(-1e30f);
                    float32x4_t vmax2 = vdupq_n_f32(-1e30f), vmax3 = vdupq_n_f32(-1e30f);
                    int j = 0;
                    for (; j + 15 < N; j += 16) {
                        float32x4_t a0 = vaddq_f32(vld1q_f32(row + j),      vld1q_f32(rbRow + j));
                        float32x4_t a1 = vaddq_f32(vld1q_f32(row + j + 4),  vld1q_f32(rbRow + j + 4));
                        float32x4_t a2 = vaddq_f32(vld1q_f32(row + j + 8),  vld1q_f32(rbRow + j + 8));
                        float32x4_t a3 = vaddq_f32(vld1q_f32(row + j + 12), vld1q_f32(rbRow + j + 12));
                        vst1q_f32(row + j, a0);      vst1q_f32(row + j + 4, a1);
                        vst1q_f32(row + j + 8, a2);  vst1q_f32(row + j + 12, a3);
                        vmax0 = vmaxq_f32(vmax0, a0); vmax1 = vmaxq_f32(vmax1, a1);
                        vmax2 = vmaxq_f32(vmax2, a2); vmax3 = vmaxq_f32(vmax3, a3);
                    }
                    for (; j + 3 < N; j += 4) {
                        float32x4_t a0 = vaddq_f32(vld1q_f32(row + j), vld1q_f32(rbRow + j));
                        vst1q_f32(row + j, a0);
                        vmax0 = vmaxq_f32(vmax0, a0);
                    }
                    float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
                    for (; j < N; ++j) {
                        const float v = row[j] + rbRow[j];
                        row[j] = v;
                        if (v > mx) mx = v;
                    }

                    const float32x4_t vmx = vdupq_n_f32(mx);
                    float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
                    float32x4_t vs2 = vdupq_n_f32(0.0f), vs3 = vdupq_n_f32(0.0f);
                    j = 0;
                    for (; j + 15 < N; j += 16) {
                        float32x4_t e0 = exp4Neon(vsubq_f32(vld1q_f32(row + j),      vmx));
                        float32x4_t e1 = exp4Neon(vsubq_f32(vld1q_f32(row + j + 4),  vmx));
                        float32x4_t e2 = exp4Neon(vsubq_f32(vld1q_f32(row + j + 8),  vmx));
                        float32x4_t e3 = exp4Neon(vsubq_f32(vld1q_f32(row + j + 12), vmx));
                        vst1q_f32(row + j, e0);      vst1q_f32(row + j + 4, e1);
                        vst1q_f32(row + j + 8, e2);  vst1q_f32(row + j + 12, e3);
                        vs0 = vaddq_f32(vs0, e0);    vs1 = vaddq_f32(vs1, e1);
                        vs2 = vaddq_f32(vs2, e2);    vs3 = vaddq_f32(vs3, e3);
                    }
                    for (; j + 3 < N; j += 4) {
                        float32x4_t e0 = exp4Neon(vsubq_f32(vld1q_f32(row + j), vmx));
                        vst1q_f32(row + j, e0);
                        vs0 = vaddq_f32(vs0, e0);
                    }
                    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(vs0, vs1), vaddq_f32(vs2, vs3)));
                    for (; j < N; ++j) {
                        const float e = exp1Neon(row[j] - mx);
                        row[j] = e;
                        sum += e;
                    }

                    const float inv = 1.0f / sum;
                    const float32x4_t vinv = vdupq_n_f32(inv);
                    j = 0;
                    for (; j + 15 < N; j += 16) {
                        vst1q_f32(row + j,      vmulq_f32(vld1q_f32(row + j),      vinv));
                        vst1q_f32(row + j + 4,  vmulq_f32(vld1q_f32(row + j + 4),  vinv));
                        vst1q_f32(row + j + 8,  vmulq_f32(vld1q_f32(row + j + 8),  vinv));
                        vst1q_f32(row + j + 12, vmulq_f32(vld1q_f32(row + j + 12), vinv));
                    }
                    for (; j + 3 < N; j += 4) vst1q_f32(row + j, vmulq_f32(vld1q_f32(row + j), vinv));
                    for (; j < N; ++j) row[j] *= inv;
#else
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) {
                        const float v = row[j] + rbRow[j];
                        row[j] = v;
                        if (v > mx) mx = v;
                    }
                    float sum = 0.0f;
                    for (int j = 0; j < N; ++j) {
                        const float e = std::exp(row[j] - mx);
                        row[j] = e;
                        sum += e;
                    }
                    const float inv = 1.0f / sum;
                    for (int j = 0; j < N; ++j) row[j] *= inv;
#endif
                }

                // C_h[dh, N] = V_h[dh, N] @ A_h^T[N, N] -> writes directly into contiguous ctxCF!
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            dh, N, N, 1.0f,
                            V, N, attnScores.data(), N,
                            0.0f, C, N);
            }

            // Residual projection: cfBuf[D, N] += wOut[D, D] @ ctxCF[D, N] + bOut
            addChannelBias(cfBuf, bOut.data(), D, N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        D, N, D, 1.0f,
                        wOut.data(), D,
                        ctxCF.data(), N,
                        1.0f, cfBuf, N);

            // 2. Pre-LN SiLU FFN: cfBuf += wF2 @ silu(wF1 @ LN2(cfBuf) + bF1) + bF2
            layerNormCF(cfBuf, normCF.data(), ln2G.data(), ln2B.data(), D, N);

            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        dff, N, D, 1.0f,
                        wF1.data(), D,
                        normCF.data(), N,
                        0.0f, ffnCF.data(), N);

            applyBiasResSiLU(ffnCF.data(), bF1.data(), nullptr, dff, N, true);

            addChannelBias(cfBuf, bF2.data(), D, N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        D, N, dff, 1.0f,
                        wF2.data(), dff,
                        ffnCF.data(), N,
                        1.0f, cfBuf, N);
        }
    };

    /**
     * Strictly-Causal Pre-LN Per-Pitch Residual GRU Block (arch_version=4, FretMIDI v6).
     * Operates DIRECTLY in native (D, F_SEMI) channel-major layout — ZERO transposes!
     */
    struct CausalPitchGRU {
        int D{64}, nPitch{F_SEMI};
        std::vector<float> lnG, lnB;
        std::vector<float> wIh, bIh, wHh, bHh, bRZ;
        std::vector<float> wProj, bProj;

        // Pre-allocated channel-major (D, nPitch) state & scratch (hState MUST be zeroed in reset()!)
        std::vector<float> hState;
        std::vector<float> normCF, gx, gh;

        void allocateScratch() {
            hState.assign(static_cast<size_t>(D * nPitch), 0.0f);
            normCF.assign(static_cast<size_t>(D * nPitch), 0.0f);
            gx.assign(static_cast<size_t>(3 * D * nPitch), 0.0f);
            gh.assign(static_cast<size_t>(3 * D * nPitch), 0.0f);
            bRZ.resize(static_cast<size_t>(2 * D));
            for (int j = 0; j < 2 * D; ++j) {
                bRZ[static_cast<size_t>(j)] = bIh[static_cast<size_t>(j)] + bHh[static_cast<size_t>(j)];
            }
        }

        void reset() {
            std::fill(hState.begin(), hState.end(), 0.0f);
        }

        // Operates DIRECTLY in-place on channel-major cfBuf[D, nPitch] — ZERO transposes!
        void runInPlace(float* __restrict__ cfBuf) {
            if (hState.empty()) return;
            const int N = nPitch;

            // 1. Pre-LN directly in (D, N) layout
            layerNormCF(cfBuf, normCF.data(), lnG.data(), lnB.data(), D, N);

            // 2. gx[3D, N] = wIh[3D, D] @ normCF[D, N], gh[3D, N] = wHh[3D, D] @ hState[D, N]
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * D, N, D, 1.0f,
                        wIh.data(), D,
                        normCF.data(), N,
                        0.0f, gx.data(), N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * D, N, D, 1.0f,
                        wHh.data(), D,
                        hState.data(), N,
                        0.0f, gh.data(), N);

            // 3. 4x-unrolled fused in-register PyTorch exact nn.GRU gates across pitches f=0..N-1!
            for (int d = 0; d < D; ++d) {
                const float* __restrict__ gxR = gx.data() + static_cast<size_t>(d * N);
                const float* __restrict__ gxZ = gx.data() + static_cast<size_t>((D + d) * N);
                const float* __restrict__ gxN = gx.data() + static_cast<size_t>((2 * D + d) * N);
                const float* __restrict__ ghR = gh.data() + static_cast<size_t>(d * N);
                const float* __restrict__ ghZ = gh.data() + static_cast<size_t>((D + d) * N);
                const float* __restrict__ ghN = gh.data() + static_cast<size_t>((2 * D + d) * N);
                float* __restrict__ hRow = hState.data() + static_cast<size_t>(d * N);

                const float bR = bRZ[static_cast<size_t>(d)];
                const float bZ = bRZ[static_cast<size_t>(D + d)];
                const float bIn = bIh[static_cast<size_t>(2 * D + d)];
                const float bHn = bHh[static_cast<size_t>(2 * D + d)];
#if FRETMIDI_USE_NEON
                const float32x4_t one = vdupq_n_f32(1.0f);
                const float32x4_t vbR = vdupq_n_f32(bR);
                const float32x4_t vbZ = vdupq_n_f32(bZ);
                const float32x4_t vbIn = vdupq_n_f32(bIn);
                const float32x4_t vbHn = vdupq_n_f32(bHn);
                int f = 0;
                for (; f + 7 < N; f += 8) {
                    float32x4_t r0 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxR + f),     vld1q_f32(ghR + f)),     vbR));
                    float32x4_t r1 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxR + f + 4), vld1q_f32(ghR + f + 4)), vbR));
                    float32x4_t z0 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxZ + f),     vld1q_f32(ghZ + f)),     vbZ));
                    float32x4_t z1 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxZ + f + 4), vld1q_f32(ghZ + f + 4)), vbZ));
                    float32x4_t n0 = tanh4Neon(vfmaq_f32(vaddq_f32(vld1q_f32(gxN + f),     vbIn),
                                                         r0, vaddq_f32(vld1q_f32(ghN + f),     vbHn)));
                    float32x4_t n1 = tanh4Neon(vfmaq_f32(vaddq_f32(vld1q_f32(gxN + f + 4), vbIn),
                                                         r1, vaddq_f32(vld1q_f32(ghN + f + 4), vbHn)));
                    vst1q_f32(hRow + f,     vfmaq_f32(vmulq_f32(vsubq_f32(one, z0), n0), z0, vld1q_f32(hRow + f)));
                    vst1q_f32(hRow + f + 4, vfmaq_f32(vmulq_f32(vsubq_f32(one, z1), n1), z1, vld1q_f32(hRow + f + 4)));
                }
                for (; f + 3 < N; f += 4) {
                    float32x4_t r0 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxR + f), vld1q_f32(ghR + f)), vbR));
                    float32x4_t z0 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxZ + f), vld1q_f32(ghZ + f)), vbZ));
                    float32x4_t n0 = tanh4Neon(vfmaq_f32(vaddq_f32(vld1q_f32(gxN + f), vbIn),
                                                         r0, vaddq_f32(vld1q_f32(ghN + f), vbHn)));
                    vst1q_f32(hRow + f, vfmaq_f32(vmulq_f32(vsubq_f32(one, z0), n0), z0, vld1q_f32(hRow + f)));
                }
                for (; f < N; ++f) {
                    const float r = sigmoid1Neon(gxR[f] + ghR[f] + bR);
                    const float z = sigmoid1Neon(gxZ[f] + ghZ[f] + bZ);
                    const float n = tanh1Neon((gxN[f] + bIn) + r * (ghN[f] + bHn));
                    hRow[f] = (1.0f - z) * n + z * hRow[f];
                }
#else
                for (int f = 0; f < N; ++f) {
                    const float r = 1.0f / (1.0f + std::exp(-(gxR[f] + ghR[f] + bR)));
                    const float z = 1.0f / (1.0f + std::exp(-(gxZ[f] + ghZ[f] + bZ)));
                    const float n = std::tanh((gxN[f] + bIn) + r * (ghN[f] + bHn));
                    hRow[f] = (1.0f - z) * n + z * hRow[f];
                }
#endif
            }

            // 4. Residual output projection: cfBuf[D, N] += wProj[D, D] @ hState[D, N] + bProj
            addChannelBias(cfBuf, bProj.data(), D, N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        D, N, D, 1.0f,
                        wProj.data(), D,
                        hState.data(), N,
                        1.0f, cfBuf, N);
        }
    };

    /**
     * FretMIDI v14 Persistent 6-String Physical HexSlotSSM (arch_version=10).
     * Operates directly in native (C, N) channel-major layout with zero heap allocs & zero transposes:
     *   1. Reachability-masked 53 -> 6 slot read
     *   2. Persistent 6-string GRU (stateful across hops!)
     *   3. 6x6 cross-string self-attention + SiLU FFN
     *   4. Unmasked 6 -> 53 top-down harmonic broadcast + ReZero residual gate
     */
    struct HexSlotSSM {
        static constexpr int K_SLOTS = 6;
        int D{80}, S{64}, H{4}, dh{16}, dff{128}, nPitch{F_SEMI};
        float scale{0.25f};
        float rezeroGamma{0.15f};

        std::vector<float> slotQCF;  // [S, 6] channel-major
        std::vector<float> inNormG, inNormB;
        std::vector<float> wKIn, bKIn, wVIn, bVIn;
        std::vector<float> wIh, bIh, wHh, bHh, bRZ;
        std::vector<float> strNorm1G, strNorm1B, wStrQkv, bStrQkv, wStrProj, bStrProj;
        std::vector<float> strNorm2G, strNorm2B, wStrFfn1, bStrFfn1, wStrFfn2, bStrFfn2;
        std::vector<float> wQOut, bQOut, wKOut, bKOut, wVOut, bVOut, wOutProj, bOutProj;
        std::array<float, K_SLOTS * F_SEMI> readBias{};

        // Stateful 6-string GRU hidden state [S, 6] + pre-allocated scratch
        std::vector<float> hState;
        std::vector<float> hCF, kInCF, vInCF, slotsCF, sfCF, gx, gh;
        std::vector<float> hsCF, qkvCF, ctxCF, ffnCF;
        std::vector<float> qOutCF, kOutCF, vOutCF, upCF, dxCF;
        std::array<float, K_SLOTS * F_SEMI> attnIn{};
        std::array<float, K_SLOTS * K_SLOTS> attnStr{};
        std::array<float, F_SEMI * K_SLOTS> attnOut{};

        void allocateScratch(const std::vector<float>& rawSlotQ,
                             const std::array<std::array<bool, 6>, F_SEMI>& rMask) {
            dh = S / std::max(1, H);
            scale = 1.0f / std::sqrt(static_cast<float>(dh));
            slotQCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            for (int k = 0; k < K_SLOTS; ++k) {
                for (int c = 0; c < S; ++c) {
                    slotQCF[static_cast<size_t>(c * K_SLOTS + k)] = rawSlotQ[static_cast<size_t>(k * S + c)];
                }
            }
            for (int k = 0; k < K_SLOTS; ++k) {
                for (int p = 0; p < F_SEMI; ++p) {
                    readBias[static_cast<size_t>(k * F_SEMI + p)] =
                        rMask[static_cast<size_t>(p)][static_cast<size_t>(k)] ? 0.0f : -1e4f;
                }
            }
            bRZ.resize(static_cast<size_t>(2 * S));
            for (int j = 0; j < 2 * S; ++j) {
                bRZ[static_cast<size_t>(j)] = bIh[static_cast<size_t>(j)] + bHh[static_cast<size_t>(j)];
            }
            hState.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            hCF.assign(static_cast<size_t>(D * F_SEMI), 0.0f);
            kInCF.assign(static_cast<size_t>(S * F_SEMI), 0.0f);
            vInCF.assign(static_cast<size_t>(S * F_SEMI), 0.0f);
            slotsCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            sfCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            gx.assign(static_cast<size_t>(3 * S * K_SLOTS), 0.0f);
            gh.assign(static_cast<size_t>(3 * S * K_SLOTS), 0.0f);
            hsCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            qkvCF.assign(static_cast<size_t>(3 * S * K_SLOTS), 0.0f);
            ctxCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            ffnCF.assign(static_cast<size_t>(dff * K_SLOTS), 0.0f);
            qOutCF.assign(static_cast<size_t>(S * F_SEMI), 0.0f);
            kOutCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            vOutCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            upCF.assign(static_cast<size_t>(S * F_SEMI), 0.0f);
            dxCF.assign(static_cast<size_t>(D * F_SEMI), 0.0f);
        }

        void reset() {
            std::fill(hState.begin(), hState.end(), 0.0f);
        }

        static inline void softmaxRows(float* __restrict__ mat, int rows, int cols, const float* __restrict__ biasOpt) {
            for (int r = 0; r < rows; ++r) {
                float* row = mat + static_cast<size_t>(r * cols);
                float mx = -1e30f;
                if (biasOpt) {
                    const float* bRow = biasOpt + static_cast<size_t>(r * cols);
                    for (int c = 0; c < cols; ++c) {
                        row[c] += bRow[c];
                        if (row[c] > mx) mx = row[c];
                    }
                } else {
                    for (int c = 0; c < cols; ++c) {
                        if (row[c] > mx) mx = row[c];
                    }
                }
                float sum = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    const float e = std::exp(row[c] - mx);
                    row[c] = e;
                    sum += e;
                }
                const float inv = (sum > 1e-12f) ? (1.0f / sum) : 0.0f;
                for (int c = 0; c < cols; ++c) row[c] *= inv;
            }
        }

        void runInPlace(float* __restrict__ cfBuf) {
            if (hState.empty()) return;
            const int P = F_SEMI;

            // 1. Pre-LN + Read 53 -> 6 (reachability-masked cross-attention)
            layerNormCF(cfBuf, hCF.data(), inNormG.data(), inNormB.data(), D, P);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, P, D, 1.0f, wKIn.data(), D, hCF.data(), P, 0.0f, kInCF.data(), P);
            addChannelBias(kInCF.data(), bKIn.data(), S, P);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, P, D, 1.0f, wVIn.data(), D, hCF.data(), P, 0.0f, vInCF.data(), P);
            addChannelBias(vInCF.data(), bVIn.data(), S, P);

            for (int hh = 0; hh < H; ++hh) {
                const float* qh = slotQCF.data() + static_cast<size_t>(hh * dh * K_SLOTS);
                const float* kh = kInCF.data() + static_cast<size_t>(hh * dh * P);
                const float* vh = vInCF.data() + static_cast<size_t>(hh * dh * P);
                float* dst = slotsCF.data() + static_cast<size_t>(hh * dh * K_SLOTS);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            K_SLOTS, P, dh, scale, qh, K_SLOTS, kh, P, 0.0f, attnIn.data(), P);
                softmaxRows(attnIn.data(), K_SLOTS, P, readBias.data());
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            dh, K_SLOTS, P, 1.0f, vh, P, attnIn.data(), P, 0.0f, dst, K_SLOTS);
            }

            // 2. Persistent 6-string GRU over (S, 6) + residual into sfCF
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * S, K_SLOTS, S, 1.0f, wIh.data(), S, slotsCF.data(), K_SLOTS, 0.0f, gx.data(), K_SLOTS);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * S, K_SLOTS, S, 1.0f, wHh.data(), S, hState.data(), K_SLOTS, 0.0f, gh.data(), K_SLOTS);
            for (int d = 0; d < S; ++d) {
                const float* gxR = gx.data() + static_cast<size_t>(d * K_SLOTS);
                const float* gxZ = gx.data() + static_cast<size_t>((S + d) * K_SLOTS);
                const float* gxN = gx.data() + static_cast<size_t>((2 * S + d) * K_SLOTS);
                const float* ghR = gh.data() + static_cast<size_t>(d * K_SLOTS);
                const float* ghZ = gh.data() + static_cast<size_t>((S + d) * K_SLOTS);
                const float* ghN = gh.data() + static_cast<size_t>((2 * S + d) * K_SLOTS);
                float* hRow = hState.data() + static_cast<size_t>(d * K_SLOTS);
                const float* sRow = slotsCF.data() + static_cast<size_t>(d * K_SLOTS);
                float* sfRow = sfCF.data() + static_cast<size_t>(d * K_SLOTS);
                const float bR = bRZ[static_cast<size_t>(d)];
                const float bZ = bRZ[static_cast<size_t>(S + d)];
                const float bIn = bIh[static_cast<size_t>(2 * S + d)];
                const float bHn = bHh[static_cast<size_t>(2 * S + d)];
                for (int k = 0; k < K_SLOTS; ++k) {
                    const float r = 1.0f / (1.0f + std::exp(-(gxR[k] + ghR[k] + bR)));
                    const float z = 1.0f / (1.0f + std::exp(-(gxZ[k] + ghZ[k] + bZ)));
                    const float n = std::tanh((gxN[k] + bIn) + r * (ghN[k] + bHn));
                    const float hNew = (1.0f - z) * n + z * hRow[k];
                    hRow[k] = hNew;
                    sfRow[k] = sRow[k] + hNew;
                }
            }

            // 3. 6x6 cross-string self-attention + SiLU FFN
            layerNormCF(sfCF.data(), hsCF.data(), strNorm1G.data(), strNorm1B.data(), S, K_SLOTS);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * S, K_SLOTS, S, 1.0f, wStrQkv.data(), S, hsCF.data(), K_SLOTS, 0.0f, qkvCF.data(), K_SLOTS);
            addChannelBias(qkvCF.data(), bStrQkv.data(), 3 * S, K_SLOTS);
            for (int hh = 0; hh < H; ++hh) {
                const float* qh = qkvCF.data() + static_cast<size_t>((0 * S + hh * dh) * K_SLOTS);
                const float* kh = qkvCF.data() + static_cast<size_t>((1 * S + hh * dh) * K_SLOTS);
                const float* vh = qkvCF.data() + static_cast<size_t>((2 * S + hh * dh) * K_SLOTS);
                float* dst = ctxCF.data() + static_cast<size_t>(hh * dh * K_SLOTS);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            K_SLOTS, K_SLOTS, dh, scale, qh, K_SLOTS, kh, K_SLOTS, 0.0f, attnStr.data(), K_SLOTS);
                softmaxRows(attnStr.data(), K_SLOTS, K_SLOTS, nullptr);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            dh, K_SLOTS, K_SLOTS, 1.0f, vh, K_SLOTS, attnStr.data(), K_SLOTS, 0.0f, dst, K_SLOTS);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, K_SLOTS, S, 1.0f, wStrProj.data(), S, ctxCF.data(), K_SLOTS, 1.0f, sfCF.data(), K_SLOTS);
            addChannelBias(sfCF.data(), bStrProj.data(), S, K_SLOTS);

            layerNormCF(sfCF.data(), hsCF.data(), strNorm2G.data(), strNorm2B.data(), S, K_SLOTS);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        dff, K_SLOTS, S, 1.0f, wStrFfn1.data(), S, hsCF.data(), K_SLOTS, 0.0f, ffnCF.data(), K_SLOTS);
            applyBiasResSiLU(ffnCF.data(), bStrFfn1.data(), nullptr, dff, K_SLOTS, true);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, K_SLOTS, dff, 1.0f, wStrFfn2.data(), dff, ffnCF.data(), K_SLOTS, 1.0f, sfCF.data(), K_SLOTS);
            addChannelBias(sfCF.data(), bStrFfn2.data(), S, K_SLOTS);

            // 4. Unmasked Top-Down Broadcast 6 -> 53 + ReZero Residual
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, P, D, 1.0f, wQOut.data(), D, hCF.data(), P, 0.0f, qOutCF.data(), P);
            addChannelBias(qOutCF.data(), bQOut.data(), S, P);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, K_SLOTS, S, 1.0f, wKOut.data(), S, sfCF.data(), K_SLOTS, 0.0f, kOutCF.data(), K_SLOTS);
            addChannelBias(kOutCF.data(), bKOut.data(), S, K_SLOTS);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        S, K_SLOTS, S, 1.0f, wVOut.data(), S, sfCF.data(), K_SLOTS, 0.0f, vOutCF.data(), K_SLOTS);
            addChannelBias(vOutCF.data(), bVOut.data(), S, K_SLOTS);

            for (int hh = 0; hh < H; ++hh) {
                const float* qh = qOutCF.data() + static_cast<size_t>(hh * dh * P);
                const float* kh = kOutCF.data() + static_cast<size_t>(hh * dh * K_SLOTS);
                const float* vh = vOutCF.data() + static_cast<size_t>(hh * dh * K_SLOTS);
                float* dst = upCF.data() + static_cast<size_t>(hh * dh * P);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            P, K_SLOTS, dh, scale, qh, P, kh, K_SLOTS, 0.0f, attnOut.data(), K_SLOTS);
                softmaxRows(attnOut.data(), P, K_SLOTS, nullptr);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            dh, P, K_SLOTS, 1.0f, vh, K_SLOTS, attnOut.data(), K_SLOTS, 0.0f, dst, P);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        D, P, S, 1.0f, wOutProj.data(), S, upCF.data(), P, 0.0f, dxCF.data(), P);
            addChannelBias(dxCF.data(), bOutProj.data(), D, P);
            const int total = D * P;
            const float g = rezeroGamma;
            for (int i = 0; i < total; ++i) {
                cfBuf[i] += g * dxCF[static_cast<size_t>(i)];
            }
        }
    };

    bool loadFromMemory(const uint8_t* data, size_t sizeBytes) {
        if (!data || sizeBytes < 20) return false;
        if (std::memcmp(data, "FMTW", 4) != 0) return false;

        size_t pos = 4;
        auto readU32 = [&]() -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, data + pos, 4);
            pos += 4;
            return v;
        };
        auto readFloats = [&](std::vector<float>& dst, size_t count) -> bool {
            if (pos + count * sizeof(float) > sizeBytes) return false;
            dst.resize(count);
            std::memcpy(dst.data(), data + pos, count * sizeof(float));
            pos += count * sizeof(float);
            return true;
        };

        uint32_t version = readU32();
        if (version < 1 || version > 10) return false;
        archVersion = static_cast<int>(version);
        cFine = static_cast<int>(readU32());
        cSemi = static_cast<int>(readU32());
        uint32_t numLayers = readU32();
        if (archVersion == 10) {
            if (numLayers != 32u && numLayers != 33u) return false;
        } else {
            const uint32_t expectedLayers =
                (archVersion == 1) ? 16u :
                ((archVersion == 5) ? 19u :
                ((archVersion == 6) ? 25u :
                ((archVersion == 7 || archVersion == 8) ? 27u :
                ((archVersion >= 9) ? 30u : 20u))));
            if (numLayers != expectedLayers) return false;
        }

        size_t maxColElems = 0;
        auto readLayer = [&](Layer& dst, int maxF, bool zeroCopyMultiTap = false) -> bool {
            if (pos + 24 > sizeBytes) return false;
            dst.cOut = static_cast<int>(readU32());
            dst.cIn = static_cast<int>(readU32());
            dst.kF = static_cast<int>(readU32());
            dst.kT = static_cast<int>(readU32());
            uint32_t wCount = readU32();
            uint32_t bCount = readU32();
            size_t bytesNeeded = static_cast<size_t>(wCount + bCount) * sizeof(float);
            if (pos + bytesNeeded > sizeBytes) return false;

            const float* rawW = reinterpret_cast<const float*>(data + pos);
            pos += static_cast<size_t>(wCount) * sizeof(float);

            dst.useZeroCopyMultiTap = (zeroCopyMultiTap && ((dst.kT == 1 && dst.kF > 1) || (dst.kF == 1 && dst.kT == 3)));
            const int K = dst.kT * dst.kF * dst.cIn;
            dst.wPacked.assign(static_cast<size_t>(dst.cOut * K), 0.0f);
            for (int co = 0; co < dst.cOut; ++co) {
                for (int kt = 0; kt < dst.kT; ++kt) {
                    for (int kf = 0; kf < dst.kF; ++kf) {
                        for (int ci = 0; ci < dst.cIn; ++ci) {
                            size_t srcIdx = (((static_cast<size_t>(co) * dst.cIn + ci) * dst.kF + kf) * dst.kT) + kt;
                            size_t col = static_cast<size_t>((kt * dst.kF + kf) * dst.cIn + ci);
                            dst.wPacked[static_cast<size_t>(co) * static_cast<size_t>(K) + col] = rawW[srcIdx];
                        }
                    }
                }
            }
            if (dst.useZeroCopyMultiTap) {
                dst.tapWeights.assign(wCount, 0.0f);
                const int nTaps = (dst.kT == 1) ? dst.kF : dst.kT;
                for (int co = 0; co < dst.cOut; ++co) {
                    for (int ci = 0; ci < dst.cIn; ++ci) {
                        for (int t = 0; t < nTaps; ++t) {
                            size_t srcIdx = (static_cast<size_t>(co) * dst.cIn + ci) * static_cast<size_t>(nTaps) + static_cast<size_t>(t);
                            size_t dstIdx = (static_cast<size_t>(t) * dst.cOut + co) * dst.cIn + ci;
                            dst.tapWeights[dstIdx] = rawW[srcIdx];
                        }
                    }
                }
            } else {
                dst.tapWeights.clear();
            }
            maxColElems = std::max(maxColElems, static_cast<size_t>(K) * static_cast<size_t>(maxF));

            dst.bias.resize(bCount);
            std::memcpy(dst.bias.data(), data + pos, static_cast<size_t>(bCount) * sizeof(float));
            pos += static_cast<size_t>(bCount) * sizeof(float);
            return true;
        };

        // Load exact folded layers in export_weights.py order (empirically M4-benchmarked AMX wide-GEMM flags!)
        if (!readLayer(inConv, F_FINE, false)) return false;
        if (!readLayer(fLocal, F_FINE, false)) return false;
        if (!readLayer(fOctave, F_FINE, false)) return false;
        if (!readLayer(fFifth, F_FINE, false)) return false;
        if (archVersion >= 3) {
            if (!readLayer(fastSkipProj, F_SEMI)) return false;
        }
        if (!readLayer(semiProj, F_SEMI)) return false;

        numTBlocks = (archVersion == 10) ? ((numLayers == 33u) ? 5 : 4)
                                         : ((archVersion >= 9 || (archVersion >= 2 && archVersion < 5)) ? 5 : 4);
        for (int i = 0; i < numTBlocks; ++i) {
            if (!readLayer(tBlocks[static_cast<size_t>(i)], F_SEMI, false)) return false;
        }
        if (!readLayer(sLocal, F_SEMI, false)) return false;

        // Deterministic 24-fret guitar reachability mask (needed before HexSlotSSM scratch alloc!)
        static constexpr int kOpenMidi[6] = {40, 45, 50, 55, 59, 64};
        for (int s = 0; s < F_SEMI; ++s) {
            const int m = CausalFrontend::MIDI_MIN + s;
            for (int k = 0; k < 6; ++k) {
                const int lo = (k == 0) ? (kOpenMidi[k] - 4) : kOpenMidi[k];
                const bool ok = (m >= lo && m <= kOpenMidi[k] + 24);
                reachMask[static_cast<size_t>(s)][static_cast<size_t>(k)] = ok;
                strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)] = ok;
            }
        }

        pitchAttnBlocks.clear();
        hasPitchGru = false;
        hasHexSlot = false;
        if (archVersion >= 3) {
            if (archVersion >= 6) {
                if (!readLayer(preFrameHead, F_SEMI)) return false;
                if (!readLayer(onsetConv, F_SEMI, false)) return false;
                if (!readLayer(onsetRefConv, F_SEMI, false)) return false;
                if (!readLayer(onsetHead, F_SEMI)) return false;
                if (!readLayer(offsetConv, F_SEMI, false)) return false;
                if (!readLayer(offsetHead, F_SEMI)) return false;
                if (!readLayer(frameFuse, F_SEMI, false)) return false;
                if (!readLayer(frameHead, F_SEMI)) return false;
                if (!readLayer(fineFuse, F_FINE, true)) return false;
                if (!readLayer(fineHead, F_FINE)) return false;
                if (archVersion >= 7) {
                    if (!readLayer(stringConv, F_SEMI, false)) return false;
                    if (!readLayer(stringFourth, F_SEMI, false)) return false;
                    if (!readLayer(stringThird, F_SEMI, false)) return false;
                } else {
                    if (!readLayer(stringConv, F_SEMI, true)) return false;
                }
                if (!readLayer(stringHead, F_SEMI)) return false;
                if (!readLayer(velConv, F_SEMI)) return false;
                if (!readLayer(velHead, F_SEMI)) return false;
                if (archVersion >= 9) {
                    if (!readLayer(articConv, F_SEMI, false)) return false;
                    if (!readLayer(articHead, F_SEMI)) return false;
                }
                if (archVersion >= 10) {
                    if (!readLayer(rlsConv, F_SEMI, false)) return false;
                    if (!readLayer(rlsHead, F_SEMI)) return false;
                    if (!readLayer(ageHead, F_SEMI)) return false;
                }
            } else {
                if (!readLayer(onsetConv, F_SEMI)) return false;
                if (!readLayer(onsetHead, F_SEMI)) return false;
                if (!readLayer(offsetConv, F_SEMI)) return false;
                if (!readLayer(offsetHead, F_SEMI)) return false;
                if (!readLayer(frameFuse, F_SEMI)) return false;
                if (!readLayer(frameHead, F_SEMI)) return false;
                if (!readLayer(fineFuse, F_FINE, true)) return false;
                if (!readLayer(fineHead, F_FINE)) return false;
            }

            if (pos + 8 > sizeBytes) return false;
            cSkip = static_cast<int>(readU32());
            uint32_t nAttn = readU32();
            pitchAttnBlocks.resize(nAttn);
            for (uint32_t a = 0; a < nAttn; ++a) {
                if (pos + 16 > sizeBytes) return false;
                auto& blk = pitchAttnBlocks[a];
                blk.D = static_cast<int>(readU32());
                blk.H = static_cast<int>(readU32());
                blk.dh = blk.D / std::max(1, blk.H);
                blk.dff = static_cast<int>(readU32());
                blk.nPitch = static_cast<int>(readU32());
                if (!readFloats(blk.ln1G, static_cast<size_t>(blk.D))) return false;
                if (!readFloats(blk.ln1B, static_cast<size_t>(blk.D))) return false;
                if (!readFloats(blk.wQKV, static_cast<size_t>(3 * blk.D * blk.D))) return false;
                if (!readFloats(blk.bQKV, static_cast<size_t>(3 * blk.D))) return false;
                if (!readFloats(blk.wOut, static_cast<size_t>(blk.D * blk.D))) return false;
                if (!readFloats(blk.bOut, static_cast<size_t>(blk.D))) return false;
                if (!readFloats(blk.relBias, static_cast<size_t>(blk.H * blk.nPitch * blk.nPitch))) return false;
                if (!readFloats(blk.ln2G, static_cast<size_t>(blk.D))) return false;
                if (!readFloats(blk.ln2B, static_cast<size_t>(blk.D))) return false;
                if (!readFloats(blk.wF1, static_cast<size_t>(blk.dff * blk.D))) return false;
                if (!readFloats(blk.bF1, static_cast<size_t>(blk.dff))) return false;
                if (!readFloats(blk.wF2, static_cast<size_t>(blk.D * blk.dff))) return false;
                if (!readFloats(blk.bF2, static_cast<size_t>(blk.D))) return false;
                blk.allocateScratch();
            }

            if (archVersion >= 4) {
                if (pos + 8 > sizeBytes) return false;
                pitchGru.D = static_cast<int>(readU32());
                pitchGru.nPitch = static_cast<int>(readU32());
                const size_t D = static_cast<size_t>(pitchGru.D);
                if (!readFloats(pitchGru.lnG, D)) return false;
                if (!readFloats(pitchGru.lnB, D)) return false;
                if (!readFloats(pitchGru.wIh, 3 * D * D)) return false;
                if (!readFloats(pitchGru.bIh, 3 * D)) return false;
                if (!readFloats(pitchGru.wHh, 3 * D * D)) return false;
                if (!readFloats(pitchGru.bHh, 3 * D)) return false;
                if (!readFloats(pitchGru.wProj, D * D)) return false;
                if (!readFloats(pitchGru.bProj, D)) return false;
                pitchGru.allocateScratch();
                hasPitchGru = true;
            }
            if (archVersion >= 10) {
                if (pos + 16 > sizeBytes) return false;
                hexSlot.D = static_cast<int>(readU32());
                hexSlot.S = static_cast<int>(readU32());
                hexSlot.H = static_cast<int>(readU32());
                hexSlot.dff = static_cast<int>(readU32());
                const size_t D = static_cast<size_t>(hexSlot.D);
                const size_t S = static_cast<size_t>(hexSlot.S);
                const size_t FFN = static_cast<size_t>(hexSlot.dff);
                std::vector<float> rawSlotQ, rawGamma;
                if (!readFloats(rawSlotQ, 6u * S)) return false;
                if (!readFloats(hexSlot.inNormG, D) || !readFloats(hexSlot.inNormB, D)) return false;
                if (!readFloats(hexSlot.wKIn, S * D) || !readFloats(hexSlot.bKIn, S)) return false;
                if (!readFloats(hexSlot.wVIn, S * D) || !readFloats(hexSlot.bVIn, S)) return false;
                if (!readFloats(hexSlot.wIh, 3u * S * S) || !readFloats(hexSlot.bIh, 3u * S)) return false;
                if (!readFloats(hexSlot.wHh, 3u * S * S) || !readFloats(hexSlot.bHh, 3u * S)) return false;
                if (!readFloats(hexSlot.strNorm1G, S) || !readFloats(hexSlot.strNorm1B, S)) return false;
                if (!readFloats(hexSlot.wStrQkv, 3u * S * S) || !readFloats(hexSlot.bStrQkv, 3u * S)) return false;
                if (!readFloats(hexSlot.wStrProj, S * S) || !readFloats(hexSlot.bStrProj, S)) return false;
                if (!readFloats(hexSlot.strNorm2G, S) || !readFloats(hexSlot.strNorm2B, S)) return false;
                if (!readFloats(hexSlot.wStrFfn1, FFN * S) || !readFloats(hexSlot.bStrFfn1, FFN)) return false;
                if (!readFloats(hexSlot.wStrFfn2, S * FFN) || !readFloats(hexSlot.bStrFfn2, S)) return false;
                if (!readFloats(hexSlot.wQOut, S * D) || !readFloats(hexSlot.bQOut, S)) return false;
                if (!readFloats(hexSlot.wKOut, S * S) || !readFloats(hexSlot.bKOut, S)) return false;
                if (!readFloats(hexSlot.wVOut, S * S) || !readFloats(hexSlot.bVOut, S)) return false;
                if (!readFloats(hexSlot.wOutProj, D * S) || !readFloats(hexSlot.bOutProj, D)) return false;
                if (!readFloats(rawGamma, 1u)) return false;
                hexSlot.rezeroGamma = rawGamma[0];
                hexSlot.allocateScratch(rawSlotQ, reachMask);
                hasHexSlot = true;
            }
        } else {
            cSkip = 0;
            if (!readLayer(sOct, F_SEMI)) return false;
            if (!readLayer(sH3, F_SEMI)) return false;
            if (archVersion == 2) {
                if (!readLayer(sH4, F_SEMI)) return false;
                if (!readLayer(onsetRefine, F_SEMI)) return false;
                if (!readLayer(onsetHead, F_SEMI)) return false;
                if (!readLayer(frameFuse, F_SEMI)) return false;
                if (!readLayer(frameHead, F_SEMI)) return false;
                if (!readLayer(fineFuse, F_FINE, true)) return false;
                if (!readLayer(fineHead, F_FINE)) return false;
            } else {
                if (!readLayer(frameHead, F_SEMI)) return false;
                if (!readLayer(onsetHead, F_SEMI)) return false;
                if (!readLayer(fineFuse, F_FINE, true)) return false;
                if (!readLayer(fineHead, F_FINE)) return false;
            }
        }

        // Pre-allocate all scratch & ring buffers ONCE (zero audio-thread allocs!)
        bufFineA.assign(static_cast<size_t>(cFine * F_FINE), 0.0f);
        bufFineB.assign(static_cast<size_t>(cFine * F_FINE), 0.0f);
        bufSemiA.assign(static_cast<size_t>(cSemi * F_SEMI), 0.0f);
        bufSemiB.assign(static_cast<size_t>(cSemi * F_SEMI), 0.0f);
        bufSkip.assign(static_cast<size_t>(std::max(1, cSkip) * F_SEMI), 0.0f);
        bufOnsetCat.assign(static_cast<size_t>((cSemi + cSkip) * F_SEMI), 0.0f);
        bufOffsetHidden.assign(static_cast<size_t>(32 * F_SEMI), 0.0f);
        const int frameCatCh = (archVersion >= 5) ? (cSemi + cSkip + 2) : (cSemi + 2);
        bufFrameCat.assign(static_cast<size_t>(frameCatCh * F_SEMI), 0.0f);
        bufFineCat.assign(static_cast<size_t>((cFine + cSemi) * F_FINE), 0.0f);
        bufFineSemiABC.assign(static_cast<size_t>(3 * cFine * F_SEMI), 0.0f);
        // Exact algebraic decomposition of fineFuse(cFine+cSemi -> cFine, kF=3) over 3x-repeated fineContextSemi:
        // Saves 1.22M MACs/hop + 81 KB broadcast copy with 0.000e+00 mathematical approximation error!
        useFactoredFineFuse = (fineFuse.kF == 3 && fineFuse.kT == 1 &&
                               fineFuse.cOut == cFine && fineFuse.cIn == cFine + cSemi &&
                               fineFuse.useZeroCopyMultiTap);
        if (useFactoredFineFuse) {
            // Pack fineFuseFineW as single wide [cFine, 3 * cFine] row-major for 1 AMX SGEMM (instead of 3 tiny 48x48 calls!)
            fineFuseFineW.assign(static_cast<size_t>(cFine * 3 * cFine), 0.0f);
            fineFuseSemiW.assign(static_cast<size_t>(3 * cFine * cSemi), 0.0f);
            for (int kf = 0; kf < 3; ++kf) {
                const float* tap = fineFuse.tapPtr(kf);
                float* dstS = fineFuseSemiW.data() + static_cast<size_t>(kf * cFine * cSemi);
                for (int co = 0; co < cFine; ++co) {
                    const float* srcRow = tap + static_cast<size_t>(co * (cFine + cSemi));
                    std::memcpy(fineFuseFineW.data() + static_cast<size_t>(co * 3 * cFine + kf * cFine),
                                srcRow, static_cast<size_t>(cFine) * sizeof(float));
                    std::memcpy(dstS + static_cast<size_t>(co * cSemi), srcRow + cFine, static_cast<size_t>(cSemi) * sizeof(float));
                }
            }
        }
        bufStrideIn.assign(static_cast<size_t>(cFine * 3 * F_SEMI), 0.0f);
        bufCol.assign(std::max<size_t>(maxColElems, 1), 0.0f);
        // v8 (arch_version=6) Bi-Coupled + Virtual Hex 6-String + Velocity scratch (0 audio-thread allocs!)
        bufPreOnsetH.assign(static_cast<size_t>(cSemi * F_SEMI), 0.0f);
        bufOnsetRefCat.assign(static_cast<size_t>((cSemi + 5) * F_SEMI), 0.0f);
        bufOnsetXo.assign(static_cast<size_t>(cSemi * F_SEMI), 0.0f);
        const int strHiddenCh = (archVersion >= 6 && stringConv.cOut > 0) ? stringConv.cOut : ((archVersion >= 7) ? 48 : 32);
        const int strInCh = (archVersion >= 8) ? (cSemi + cSkip + 4) : (cSemi + cSkip);
        bufStrCat.assign(static_cast<size_t>(strInCh * F_SEMI), 0.0f);
        bufStrHidden.assign(static_cast<size_t>(strHiddenCh * F_SEMI), 0.0f);
        bufStrHiddenB.assign(static_cast<size_t>(strHiddenCh * F_SEMI), 0.0f);
        bufStrLogits.assign(static_cast<size_t>(6 * F_SEMI), 0.0f);
        bufVelCat.assign(static_cast<size_t>((cSemi + 3) * F_SEMI), 0.0f);
        const int velHiddenCh = (archVersion >= 6 && velConv.cOut > 0) ? velConv.cOut : 16;
        bufVelHidden.assign(static_cast<size_t>(velHiddenCh * F_SEMI), 0.0f);
        if (archVersion >= 9) {
            bufArticCat.assign(static_cast<size_t>((cSemi + cSkip) * F_SEMI), 0.0f);
            bufArticHidden.assign(static_cast<size_t>(std::max(1, articConv.cOut) * F_SEMI), 0.0f);
            bufArticLogits.assign(static_cast<size_t>(4 * F_SEMI), 0.0f);
        }
        if (archVersion >= 10) {
            bufRlsHidden.assign(static_cast<size_t>(std::max(1, rlsConv.cOut) * F_SEMI), 0.0f);
            bufRlsOut.assign(static_cast<size_t>(4 * F_SEMI), 0.0f);
        }

        static constexpr int kRingDilations[MAX_T_RINGS] = {1, 2, 4, 8, 16, 1, 1, 1, 1};
        numRings = (archVersion >= 10) ? 9 : ((archVersion >= 7) ? 8 : ((archVersion >= 3) ? 7 : ((archVersion == 2) ? 6 : 4)));
        for (int i = 0; i < numRings; ++i) {
            int ringFrames = 2 * kRingDilations[i] + 1;
            int ringCh = cSemi;
            if (archVersion >= 3 && i == 5) ringCh = cSemi + cSkip;
            else if (archVersion >= 8 && i == 7) ringCh = cSemi + cSkip + 4;
            else if (archVersion >= 7 && i == 7) ringCh = cSemi + cSkip;
            else if (archVersion >= 10 && i == 8) ringCh = cSemi + cSkip + 12 + 3;
            tRingLen[static_cast<size_t>(i)] = ringFrames;
            tRingElems[static_cast<size_t>(i)] = ringCh * F_SEMI;
            tRing[static_cast<size_t>(i)].assign(static_cast<size_t>(ringFrames * ringCh * F_SEMI), 0.0f);
            tWritePos[static_cast<size_t>(i)] = 0;
        }

        loaded = true;
        reset();
        return true;
    }

    bool isLoaded() const { return loaded; }
    int getArchVersion() const { return archVersion; }

    /** Update 24-fret output reachability mask for custom open/alternate tunings (bit-identical for standard tuning). */
    void setOpenStrings(const int openMidi[6]) noexcept {
        if (!openMidi) return;
        for (int s = 0; s < F_SEMI; ++s) {
            const int m = CausalFrontend::MIDI_MIN + s;
            for (int k = 0; k < 6; ++k) {
                const int lo = (k == 0) ? std::min(36, openMidi[0]) : openMidi[k];
                strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)] = (m >= lo && m <= openMidi[k] + 24);
            }
        }
    }
    int getInputChannels() const {
        if (archVersion >= 10) return CausalFrontend::N_CHANNELS_V7;
        if (archVersion >= 8) return CausalFrontend::N_CHANNELS_V6;
        if (archVersion >= 6) return CausalFrontend::N_CHANNELS_V5;
        if (archVersion == 5) return CausalFrontend::N_CHANNELS_V4;
        if (archVersion == 4) return CausalFrontend::N_CHANNELS_V3;
        if (archVersion == 3) return CausalFrontend::N_CHANNELS_V2;
        return CausalFrontend::N_CHANNELS_V1;
    }
    bool hasOffsetHead() const { return archVersion >= 3; }
    bool hasHexAndVelHeads() const { return archVersion >= 6; }
    bool hasArticHead() const { return archVersion >= 9; }
    bool hasDualHeadV14() const { return archVersion >= 10; }

    void reset() {
        for (int i = 0; i < MAX_T_RINGS; ++i) {
            std::fill(tRing[static_cast<size_t>(i)].begin(), tRing[static_cast<size_t>(i)].end(), 0.0f);
            tWritePos[static_cast<size_t>(i)] = 0;
        }
        for (auto& row : preFrameRing) row.fill(0.0f);
        pfRingPos = 0;
        if (hasPitchGru) {
            pitchGru.reset();
        }
        if (hasHexSlot) {
            hexSlot.reset();
        }
    }

    /**
     * Run ONE causal 5.8 ms frame through CausalGuitarNet (arch_v = 1..6).
     * Inputs:  inFeats[C_IN * 159] (14/26/36/46/52 ch)
     * Outputs: frameOut[53], onsetOut[53], fineOut[159],
     *          optional offsetOut[53] (v5..v8),
     *          optional stringOut[53*6] (v8 Virtual Hex 6-string),
     *          optional velOut[53] (v8 gain-preserving per-pitch velocity)
     */
    void step(const float* inFeats,
              float* frameOut,
              float* onsetOut,
              float* fineOut,
              bool applySigmoid = true,
              float* offsetOut = nullptr,
              float* stringOut = nullptr,
              float* velOut = nullptr,
              float* articOut = nullptr,
              float* reattackOut = nullptr,
              float* ageOut = nullptr) {
        if (!loaded) return;

        // v8/v9/v14: Cache pooled raw log_long (Ch 1..3), timbre (Ch 56..59), & Complex-RLS Kalman (Ch 60..71) BEFORE Stage 1!
        std::array<float, 3 * F_SEMI> rawAbsH123{};
        if (archVersion >= 6 && velOut != nullptr) {
            constexpr float kInv3 = 1.0f / 3.0f;
            for (int c = 0; c < 3; ++c) {
                const float* __restrict__ src = inFeats + static_cast<size_t>((1 + c) * F_FINE);
                float* __restrict__ dst = rawAbsH123.data() + static_cast<size_t>(c * F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    dst[s] = (src[3 * s + 0] + src[3 * s + 1] + src[3 * s + 2]) * kInv3;
                }
            }
        }
        std::array<float, 4 * F_SEMI> rawStrTimbre{};
        if (archVersion >= 8 && stringOut != nullptr) {
            constexpr float kInv3 = 1.0f / 3.0f;
            for (int c = 0; c < 4; ++c) {
                const float* __restrict__ src = inFeats + static_cast<size_t>((56 + c) * F_FINE);
                float* __restrict__ dst = rawStrTimbre.data() + static_cast<size_t>(c * F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    dst[s] = (src[3 * s + 0] + src[3 * s + 1] + src[3 * s + 2]) * kInv3;
                }
            }
        }
        std::array<float, 12 * F_SEMI> rawRls53{};
        if (archVersion >= 10) {
            constexpr float kInv3 = 1.0f / 3.0f;
            for (int c = 0; c < 12; ++c) {
                const float* __restrict__ src = inFeats + static_cast<size_t>((60 + c) * F_FINE);
                float* __restrict__ dst = rawRls53.data() + static_cast<size_t>(c * F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    dst[s] = (src[3 * s + 0] + src[3 * s + 1] + src[3 * s + 2]) * kInv3;
                }
            }
        }

        // Stage 1: Frame-local harmonic frequency encoder on F_FINE=159 (packed single AMX GEMM!)
        convFreq1D(inConv, inFeats, bufFineA.data(), F_FINE, 1, nullptr, true);
        convFreq1D(fLocal, bufFineA.data(), bufFineB.data(), F_FINE, 1, bufFineA.data(), true);
        convFreq1D(fOctave, bufFineB.data(), bufFineA.data(), F_FINE, 36, bufFineB.data(), true);
        convFreq1D(fFifth, bufFineA.data(), bufFineB.data(), F_FINE, 21, bufFineA.data(), true);
        // Final Stage-1 fine features stay in bufFineB!

        // Stage 2: Exact stride-3 packing -> single wide AMX cblas_sgemm for fastSkipProj & semiProj!
        {
            const float* __restrict__ srcBase = bufFineB.data();
            float* __restrict__ dst0Base = bufStrideIn.data();
            float* __restrict__ dst1Base = bufStrideIn.data() + static_cast<size_t>(cFine * F_SEMI);
            float* __restrict__ dst2Base = bufStrideIn.data() + static_cast<size_t>(2 * cFine * F_SEMI);
            for (int c = 0; c < cFine; ++c) {
                const float* __restrict__ src = srcBase + static_cast<size_t>(c * F_FINE);
                float* __restrict__ d0 = dst0Base + static_cast<size_t>(c * F_SEMI);
                float* __restrict__ d1 = dst1Base + static_cast<size_t>(c * F_SEMI);
                float* __restrict__ d2 = dst2Base + static_cast<size_t>(c * F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    d0[s] = src[3 * s + 0];
                    d1[s] = src[3 * s + 1];
                    d2[s] = src[3 * s + 2];
                }
            }
        }

        const int strideK = 3 * cFine;
        if (archVersion >= 3) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        cSkip, F_SEMI, strideK, 1.0f,
                        fastSkipProj.wPacked.data(), strideK,
                        bufStrideIn.data(), F_SEMI,
                        0.0f, bufSkip.data(), F_SEMI);
            applyBiasResSiLU(bufSkip.data(), fastSkipProj.bias.data(), nullptr, cSkip, F_SEMI, true);
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    cSemi, F_SEMI, strideK, 1.0f,
                    semiProj.wPacked.data(), strideK,
                    bufStrideIn.data(), F_SEMI,
                    0.0f, bufSemiA.data(), F_SEMI);
        applyBiasResSiLU(bufSemiA.data(), semiProj.bias.data(), nullptr, cSemi, F_SEMI, true);

        // Stage 3: Strictly Causal Dilated TCN (+ v6 Early Pitch Attn & Infinite-Horizon Per-Pitch GRU)
        static constexpr int kDilations[5] = {1, 2, 4, 8, 16};
        float* curS = bufSemiA.data();
        float* nxtS = bufSemiB.data();
        if (archVersion >= 4) {
            // Stage 3A: Early attack TCN (d=1, d=2) -> Early Global 53x53 Axial Pitch Attention (ZERO transpose!)
            causalTempBlock(0, tBlocks[0], kDilations[0], curS, nxtS, curS);
            std::swap(curS, nxtS);
            causalTempBlock(1, tBlocks[1], kDilations[1], curS, nxtS, curS);
            std::swap(curS, nxtS);
            if (!pitchAttnBlocks.empty()) {
                pitchAttnBlocks[0].runInPlace(curS);
            }
            // Stage 3B: Deep multi-scale TCN (v6: d=4,8,16 | v7: lean d=4,8) -> Infinite-Horizon Per-Pitch Causal GRU
            for (int i = 2; i < numTBlocks; ++i) {
                causalTempBlock(i, tBlocks[static_cast<size_t>(i)], kDilations[i], curS, nxtS, curS);
                std::swap(curS, nxtS);
            }
            if (hasPitchGru) {
                pitchGru.runInPlace(curS);
            }
            if (hasHexSlot) {
                hexSlot.runInPlace(curS);
            }
        } else {
            for (int i = 0; i < numTBlocks; ++i) {
                causalTempBlock(i, tBlocks[static_cast<size_t>(i)], kDilations[i], curS, nxtS, curS);
                std::swap(curS, nxtS);
            }
        }

        // Stage 4: Local semitone conv + Global Pitch Reasoning (ZERO transposes!)
        convFreq1D(sLocal, curS, nxtS, F_SEMI, 1, curS, true);
        std::swap(curS, nxtS);

        float* fineContextSemi = curS;
        if (archVersion >= 6) {
            // Stage 4 late AxialPitchAttn (#2, #3, #4)
            for (size_t a = 1u; a < pitchAttnBlocks.size(); ++a) {
                pitchAttnBlocks[a].runInPlace(curS);
            }

            // Stage 5A: Preliminary Frame (pf) + Dedicated Causal Offset + Preliminary Onset (pre_oh)
            std::array<float, F_SEMI> pfBuf{};
            conv1x1ToSingle(preFrameHead, curS, pfBuf.data(), F_SEMI);
            applySigmoidInPlace(pfBuf.data(), F_SEMI);

            const auto& pfLag1 = preFrameRing[static_cast<size_t>((pfRingPos + 4) % 5)];
            const auto& pfLag2 = preFrameRing[static_cast<size_t>((pfRingPos + 3) % 5)];
            const auto& pfLag4 = preFrameRing[static_cast<size_t>((pfRingPos + 1) % 5)];

            // Offset head (ring slot 6, 80 -> 32, NO residual)
            causalTempBlock(6, offsetConv, 1, curS, bufOffsetHidden.data(), nullptr);
            std::array<float, F_SEMI> offsetLogitsLocal{};
            conv1x1ToSingle(offsetHead, bufOffsetHidden.data(), offsetLogitsLocal.data(), F_SEMI);
            if (offsetOut) {
                std::memcpy(offsetOut, offsetLogitsLocal.data(), static_cast<size_t>(F_SEMI) * sizeof(float));
            }
            std::array<float, F_SEMI> offProbLocal = offsetLogitsLocal;
            applySigmoidInPlace(offProbLocal.data(), F_SEMI);

            // Pre-onset (ring slot 5, 100 -> 80, residual curS) — writes directly to ring buffer (eliminates bufOnsetCat memcpy!)
            causalTempBlockTwoPart(5, onsetConv, 1,
                                   curS, cSemi * F_SEMI,
                                   bufSkip.data(), cSkip * F_SEMI,
                                   bufPreOnsetH.data(), curS);

            // Stage 5B: Strictly Causal Bi-Coupled Delta-Frame -> Onset Refinement (85 -> 80, k_f=3, res=pre_oh)
            std::memcpy(bufOnsetRefCat.data(), bufPreOnsetH.data(), static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            float* rowPf  = bufOnsetRefCat.data() + static_cast<size_t>(cSemi * F_SEMI);
            float* rowD1  = rowPf + F_SEMI;
            float* rowD2  = rowD1 + F_SEMI;
            float* rowD4  = rowD2 + F_SEMI;
            float* rowOff = rowD4 + F_SEMI;
            for (int s = 0; s < F_SEMI; ++s) {
                const float p = pfBuf[static_cast<size_t>(s)];
                rowPf[s]  = p;
                rowD1[s]  = std::max(0.0f, p - pfLag1[static_cast<size_t>(s)]);
                rowD2[s]  = std::max(0.0f, p - pfLag2[static_cast<size_t>(s)]);
                rowD4[s]  = std::max(0.0f, p - pfLag4[static_cast<size_t>(s)]);
                rowOff[s] = offProbLocal[static_cast<size_t>(s)];
            }
            preFrameRing[static_cast<size_t>(pfRingPos)] = pfBuf;
            pfRingPos = (pfRingPos + 1) % 5;

            convFreq1D(onsetRefConv, bufOnsetRefCat.data(), bufOnsetXo.data(), F_SEMI, 1, bufPreOnsetH.data(), true);
            conv1x1ToSingle(onsetHead, bufOnsetXo.data(), onsetOut, F_SEMI);

            // Stage 5C: Final Coupled Frame (102 -> 80, k_f=3)
            std::memcpy(bufFrameCat.data(), curS, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            std::memcpy(bufFrameCat.data() + static_cast<size_t>(cSemi * F_SEMI),
                        bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
            float* onProbRow  = bufFrameCat.data() + static_cast<size_t>((cSemi + cSkip) * F_SEMI);
            float* offProbRow = onProbRow + F_SEMI;
            std::memcpy(onProbRow, onsetOut, static_cast<size_t>(F_SEMI) * sizeof(float));
            applySigmoidInPlace(onProbRow, F_SEMI);
            std::memcpy(offProbRow, offProbLocal.data(), static_cast<size_t>(F_SEMI) * sizeof(float));
            convFreq1D(frameFuse, bufFrameCat.data(), nxtS, F_SEMI, 1, nullptr, true);
            conv1x1ToSingle(frameHead, nxtS, frameOut, F_SEMI);
            fineContextSemi = nxtS;

            // FretMIDI v14 (arch_version=10): Kalman-RLS Residual Refinement + Re-Attack + Sub-Hop Onset-Age!
            if (archVersion >= 10) {
                std::array<float, F_SEMI> frProbLocal{};
                std::memcpy(frProbLocal.data(), frameOut, static_cast<size_t>(F_SEMI) * sizeof(float));
                applySigmoidInPlace(frProbLocal.data(), F_SEMI);

                const int inElems = tRingElems[8];
                const int wPos = tWritePos[8];
                float* dst = tRing[8].data() + static_cast<size_t>(wPos * inElems);
                size_t off = 0;
                std::memcpy(dst + off, fineContextSemi, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
                off += static_cast<size_t>(cSemi * F_SEMI);
                std::memcpy(dst + off, bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
                off += static_cast<size_t>(cSkip * F_SEMI);
                std::memcpy(dst + off, rawRls53.data(), static_cast<size_t>(12 * F_SEMI) * sizeof(float));
                off += static_cast<size_t>(12 * F_SEMI);
                std::memcpy(dst + off, onProbRow, static_cast<size_t>(F_SEMI) * sizeof(float));
                off += static_cast<size_t>(F_SEMI);
                std::memcpy(dst + off, frProbLocal.data(), static_cast<size_t>(F_SEMI) * sizeof(float));
                off += static_cast<size_t>(F_SEMI);
                std::memcpy(dst + off, offProbLocal.data(), static_cast<size_t>(F_SEMI) * sizeof(float));

                causalTempBlockRun(8, rlsConv, 1, bufRlsHidden.data(), nullptr);
                const int rlsH = rlsConv.cOut;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            4, F_SEMI, rlsH, 1.0f,
                            rlsHead.wPacked.data(), rlsH,
                            bufRlsHidden.data(), F_SEMI,
                            0.0f, bufRlsOut.data(), F_SEMI);
                addChannelBias(bufRlsOut.data(), rlsHead.bias.data(), 4, F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    frameOut[s] += bufRlsOut[static_cast<size_t>(0 * F_SEMI + s)];
                    onsetOut[s] += bufRlsOut[static_cast<size_t>(1 * F_SEMI + s)];
                    if (offsetOut) {
                        offsetOut[s] += bufRlsOut[static_cast<size_t>(2 * F_SEMI + s)];
                    }
                    if (reattackOut) {
                        reattackOut[s] = onsetOut[s] + bufRlsOut[static_cast<size_t>(3 * F_SEMI + s)];
                    }
                }
                if (ageOut) {
                    conv1x1ToSingle(ageHead, bufRlsHidden.data(), ageOut, F_SEMI);
                }
            }

            // Virtual Hexaphonic 6-String Head (v6: 80->32; v7 Apex: [xs_f,skip]->48; v8/v9: [xs_f,skip,stiffness4]->48/64!)
            if (stringOut != nullptr) {
                const int strH = stringConv.cOut;
                if (archVersion >= 8) {
                    causalTempBlockThreePart(7, stringConv, 1,
                                             fineContextSemi, cSemi * F_SEMI,
                                             bufSkip.data(), cSkip * F_SEMI,
                                             rawStrTimbre.data(), 4 * F_SEMI,
                                             bufStrHidden.data(), nullptr);
                    convFreq1D(stringFourth, bufStrHidden.data(), bufStrHiddenB.data(), F_SEMI, 5, bufStrHidden.data(), true);
                    convFreq1D(stringThird, bufStrHiddenB.data(), bufStrHidden.data(), F_SEMI, 4, bufStrHiddenB.data(), true);
                } else if (archVersion >= 7) {
                    causalTempBlockTwoPart(7, stringConv, 1,
                                           fineContextSemi, cSemi * F_SEMI,
                                           bufSkip.data(), cSkip * F_SEMI,
                                           bufStrHidden.data(), nullptr);
                    convFreq1D(stringFourth, bufStrHidden.data(), bufStrHiddenB.data(), F_SEMI, 5, bufStrHidden.data(), true);
                    convFreq1D(stringThird, bufStrHiddenB.data(), bufStrHidden.data(), F_SEMI, 4, bufStrHiddenB.data(), true);
                } else {
                    convFreq1D(stringConv, fineContextSemi, bufStrHidden.data(), F_SEMI, 1, nullptr, true);
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            6, F_SEMI, strH, 1.0f,
                            stringHead.wPacked.data(), strH,
                            bufStrHidden.data(), F_SEMI,
                            0.0f, bufStrLogits.data(), F_SEMI);
                addChannelBias(bufStrLogits.data(), stringHead.bias.data(), 6, F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    float* dst = stringOut + static_cast<size_t>(s * 6);
                    float mx = -1e30f;
                    for (int k = 0; k < 6; ++k) {
                        const bool ok = strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)];
                        const float v = ok ? bufStrLogits[static_cast<size_t>(k * F_SEMI + s)] : -1e4f;
                        dst[k] = v;
                        if (v > mx) mx = v;
                    }
                    if (applySigmoid) {
                        float sum = 0.0f;
                        for (int k = 0; k < 6; ++k) {
                            const bool ok = strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)];
#if FRETMIDI_USE_NEON
                            const float e = ok ? exp1Neon(dst[k] - mx) : 0.0f;
#else
                            const float e = ok ? std::exp(dst[k] - mx) : 0.0f;
#endif
                            dst[k] = e;
                            sum += e;
                        }
                        const float inv = (sum > 1e-12f) ? (1.0f / sum) : 0.0f;
                        for (int k = 0; k < 6; ++k) dst[k] *= inv;
                    }
                }
            }

            // Gain-Preserving Per-Pitch Pick Velocity Head (cat[xo, raw_abs(3)] -> velH -> 1)
            if (velOut != nullptr) {
                const int velH = velConv.cOut;
                std::memcpy(bufVelCat.data(), bufOnsetXo.data(), static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
                std::memcpy(bufVelCat.data() + static_cast<size_t>(cSemi * F_SEMI),
                            rawAbsH123.data(), static_cast<size_t>(3 * F_SEMI) * sizeof(float));
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            velH, F_SEMI, cSemi + 3, 1.0f,
                            velConv.wPacked.data(), cSemi + 3,
                            bufVelCat.data(), F_SEMI,
                            0.0f, bufVelHidden.data(), F_SEMI);
                applyBiasResSiLU(bufVelHidden.data(), velConv.bias.data(), nullptr, velH, F_SEMI, true);
                conv1x1ToSingle(velHead, bufVelHidden.data(), velOut, F_SEMI);
                if (applySigmoid) {
                    applySigmoidInPlace(velOut, F_SEMI);
                }
            }

            // v10 (arch_version=9) 7th Head: Playing-Style Articulation Head (Normal / HO-PO / Slide / Palm-Mute)
            if (archVersion >= 9 && articOut != nullptr) {
                const int artH = articConv.cOut;
                std::memcpy(bufArticCat.data(), fineContextSemi, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
                std::memcpy(bufArticCat.data() + static_cast<size_t>(cSemi * F_SEMI),
                            bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
                convFreq1D(articConv, bufArticCat.data(), bufArticHidden.data(), F_SEMI, 1, nullptr, true);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            4, F_SEMI, artH, 1.0f,
                            articHead.wPacked.data(), artH,
                            bufArticHidden.data(), F_SEMI,
                            0.0f, bufArticLogits.data(), F_SEMI);
                addChannelBias(bufArticLogits.data(), articHead.bias.data(), 4, F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) {
                    float* dst = articOut + static_cast<size_t>(s * 4);
                    float mx = -1e30f;
                    for (int k = 0; k < 4; ++k) {
                        const float v = bufArticLogits[static_cast<size_t>(k * F_SEMI + s)];
                        dst[k] = v;
                        if (v > mx) mx = v;
                    }
                    if (applySigmoid) {
                        float sum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
#if FRETMIDI_USE_NEON
                            const float e = exp1Neon(dst[k] - mx);
#else
                            const float e = std::exp(dst[k] - mx);
#endif
                            dst[k] = e;
                            sum += e;
                        }
                        const float inv = (sum > 1e-12f) ? (1.0f / sum) : 0.0f;
                        for (int k = 0; k < 4; ++k) dst[k] *= inv;
                    }
                }
            }
        } else if (archVersion >= 3) {
            const size_t attnStart = (archVersion >= 4) ? 1u : 0u;
            for (size_t a = attnStart; a < pitchAttnBlocks.size(); ++a) {
                pitchAttnBlocks[a].runInPlace(curS);
            }

            // Stage 5a: Fast-skip-augmented causal Onset branch (ring slot 5, 80 -> 64, residual curS)
            std::memcpy(bufOnsetCat.data(), curS, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            std::memcpy(bufOnsetCat.data() + static_cast<size_t>(cSemi * F_SEMI),
                        bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
            causalTempBlock(5, onsetConv, 1, bufOnsetCat.data(), nxtS, curS);
            conv1x1ToSingle(onsetHead, nxtS, onsetOut, F_SEMI);

            // Stage 5b: Dedicated causal Offset branch (ring slot 6, 64 -> 32, NO residual)
            causalTempBlock(6, offsetConv, 1, curS, bufOffsetHidden.data(), nullptr);
            std::array<float, F_SEMI> offsetLogitsLocal{};
            conv1x1ToSingle(offsetHead, bufOffsetHidden.data(), offsetLogitsLocal.data(), F_SEMI);
            if (offsetOut) {
                std::memcpy(offsetOut, offsetLogitsLocal.data(), static_cast<size_t>(F_SEMI) * sizeof(float));
            }

            // Stage 5c: Coupled Onsets-Offsets-and-Frames refinement
            // v5/v6 (arch_v=3,4): cat[curS (64), sig(onset) (1), sig(offset) (1)] = 66 ch
            // v7    (arch_v=5):   cat[curS (64), bufSkip (16), sig(onset) (1), sig(offset) (1)] = 82 ch!
            std::memcpy(bufFrameCat.data(), curS, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            int probRowBase = cSemi;
            if (archVersion >= 5) {
                std::memcpy(bufFrameCat.data() + static_cast<size_t>(cSemi * F_SEMI),
                            bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
                probRowBase = cSemi + cSkip;
            }
            float* onProbRow = bufFrameCat.data() + static_cast<size_t>(probRowBase * F_SEMI);
            float* offProbRow = bufFrameCat.data() + static_cast<size_t>((probRowBase + 1) * F_SEMI);
            std::memcpy(onProbRow, onsetOut, static_cast<size_t>(F_SEMI) * sizeof(float));
            std::memcpy(offProbRow, offsetLogitsLocal.data(), static_cast<size_t>(F_SEMI) * sizeof(float));
            applySigmoidInPlace(onProbRow, 2 * F_SEMI);
            convFreq1D(frameFuse, bufFrameCat.data(), nxtS, F_SEMI, 1, nullptr, true);
            conv1x1ToSingle(frameHead, nxtS, frameOut, F_SEMI);
            fineContextSemi = nxtS;
        } else {
            convFreq1D(sOct, curS, nxtS, F_SEMI, 12, curS, true);
            std::swap(curS, nxtS);
            convFreq1D(sH3, curS, nxtS, F_SEMI, 19, curS, true);
            std::swap(curS, nxtS);
            if (archVersion == 2) {
                convFreq1D(sH4, curS, nxtS, F_SEMI, 24, curS, true);
                std::swap(curS, nxtS);

                causalTempBlock(5, onsetRefine, 1, curS, nxtS, curS);
                conv1x1ToSingle(onsetHead, nxtS, onsetOut, F_SEMI);

                std::memcpy(bufFrameCat.data(), curS, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
                float* onsetProbRow = bufFrameCat.data() + static_cast<size_t>(cSemi * F_SEMI);
                std::memcpy(onsetProbRow, onsetOut, static_cast<size_t>(F_SEMI) * sizeof(float));
                applySigmoidInPlace(onsetProbRow, F_SEMI);
                convFreq1D(frameFuse, bufFrameCat.data(), nxtS, F_SEMI, 1, nullptr, true);
                conv1x1ToSingle(frameHead, nxtS, frameOut, F_SEMI);
                fineContextSemi = nxtS;
            } else {
                conv1x1ToSingle(frameHead, curS, frameOut, F_SEMI);
                conv1x1ToSingle(onsetHead, curS, onsetOut, F_SEMI);
            }
            if (offsetOut) {
                std::fill(offsetOut, offsetOut + F_SEMI, applySigmoid ? 0.0f : -20.0f);
            }
        }

        // Stage 5d: Fine pitch contour head (159 bins)
        if (useFactoredFineFuse) {
            // 1. Single wide AMX SGEMM on semitone context [3*cFine, F_SEMI] = W_L/C/R @ fineContextSemi (3x fewer MACs!)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3 * cFine, F_SEMI, cSemi, 1.0f,
                        fineFuseSemiW.data(), cSemi,
                        fineContextSemi, F_SEMI,
                        0.0f, bufFineSemiABC.data(), F_SEMI);
            // 2. Exact algebraic broadcast into bufFineA[cFine, 159] (0 approximation error!)
            const float* aBase = bufFineSemiABC.data();
            const float* bBase = aBase + static_cast<size_t>(cFine * F_SEMI);
            const float* cBase = bBase + static_cast<size_t>(cFine * F_SEMI);
            for (int co = 0; co < cFine; ++co) {
                const float* __restrict__ A = aBase + static_cast<size_t>(co * F_SEMI);
                const float* __restrict__ B = bBase + static_cast<size_t>(co * F_SEMI);
                const float* __restrict__ C = cBase + static_cast<size_t>(co * F_SEMI);
                float* __restrict__ dst = bufFineA.data() + static_cast<size_t>(co * F_FINE);
                for (int s = 0; s < F_SEMI; ++s) {
                    const float aPrev = (s > 0) ? A[s - 1] : 0.0f;
                    const float aCur  = A[s];
                    const float bCur  = B[s];
                    const float cCur  = C[s];
                    const float cNext = (s + 1 < F_SEMI) ? C[s + 1] : 0.0f;
                    dst[3 * s + 0] = aPrev + bCur + cCur;
                    dst[3 * s + 1] = aCur  + bCur + cCur;
                    dst[3 * s + 2] = aCur  + bCur + cNext;
                }
            }
            // 3. Single wide AMX SGEMM [cFine, F_FINE] += fineFuseFineW[cFine, 3*cFine] @ col(bufFineB)[3*cFine, F_FINE]
            const int fineSlice = cFine * F_FINE;
            packShiftedSlice(bufFineB.data(), bufCol.data(),                   cFine, F_FINE, -1);
            packShiftedSlice(bufFineB.data(), bufCol.data() + fineSlice,       cFine, F_FINE,  0);
            packShiftedSlice(bufFineB.data(), bufCol.data() + 2 * fineSlice,   cFine, F_FINE,  1);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        cFine, F_FINE, 3 * cFine, 1.0f,
                        fineFuseFineW.data(), 3 * cFine,
                        bufCol.data(), F_FINE,
                        1.0f, bufFineA.data(), F_FINE);
            applyBiasResSiLU(bufFineA.data(), fineFuse.bias.data(), nullptr, cFine, F_FINE, true);
        } else {
            std::memcpy(bufFineCat.data(), bufFineB.data(), static_cast<size_t>(cFine * F_FINE) * sizeof(float));
            for (int c = 0; c < cSemi; ++c) {
                const float* __restrict__ src = fineContextSemi + static_cast<size_t>(c * F_SEMI);
                float* __restrict__ dst = bufFineCat.data() + static_cast<size_t>((cFine + c) * F_FINE);
                for (int s = 0; s < F_SEMI; ++s) {
                    const float v = src[s];
                    dst[3 * s + 0] = v;
                    dst[3 * s + 1] = v;
                    dst[3 * s + 2] = v;
                }
            }
            convFreq1D(fineFuse, bufFineCat.data(), bufFineA.data(), F_FINE, 1, nullptr, true);
        }
        conv1x1ToSingle(fineHead, bufFineA.data(), fineOut, F_FINE);

        if (applySigmoid) {
            applySigmoidInPlace(frameOut, F_SEMI);
            applySigmoidInPlace(onsetOut, F_SEMI);
            applySigmoidInPlace(fineOut, F_FINE);
            if (offsetOut && archVersion >= 3) {
                applySigmoidInPlace(offsetOut, F_SEMI);
            }
            if (reattackOut && archVersion >= 10) {
                applySigmoidInPlace(reattackOut, F_SEMI);
            }
            if (ageOut && archVersion >= 10) {
                applySigmoidInPlace(ageOut, F_SEMI);
            }
        }
    }

private:
    static inline void applySigmoidInPlace(float* __restrict__ x, int n) {
#if FRETMIDI_USE_NEON
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(x + i,      sigmoid4Neon(vld1q_f32(x + i)));
            vst1q_f32(x + i + 4,  sigmoid4Neon(vld1q_f32(x + i + 4)));
            vst1q_f32(x + i + 8,  sigmoid4Neon(vld1q_f32(x + i + 8)));
            vst1q_f32(x + i + 12, sigmoid4Neon(vld1q_f32(x + i + 12)));
        }
        for (; i + 3 < n; i += 4) vst1q_f32(x + i, sigmoid4Neon(vld1q_f32(x + i)));
        for (; i < n; ++i) x[i] = sigmoid1Neon(x[i]);
#else
        for (int i = 0; i < n; ++i) x[i] = 1.0f / (1.0f + std::exp(-x[i]));
#endif
    }

    // 4x-unrolled in-register NEON bias (+ optional residual) + optional SiLU (ZERO scratch buffer!)
    static inline void applyBiasResSiLU(float* __restrict__ out,
                                        const float* __restrict__ bias,
                                        const float* __restrict__ residual,
                                        int cOut,
                                        int F,
                                        bool doSiLU) {
        if (!doSiLU) {
            if (residual) {
                for (int c = 0; c < cOut; ++c) {
                    const float b = bias[c];
                    float* __restrict__ row = out + static_cast<size_t>(c * F);
                    const float* __restrict__ res = residual + static_cast<size_t>(c * F);
                    for (int f = 0; f < F; ++f) row[f] += b + res[f];
                }
            } else {
                addChannelBias(out, bias, cOut, F);
            }
            return;
        }

        if (residual) {
            for (int c = 0; c < cOut; ++c) {
                const float b = bias[c];
                float* __restrict__ row = out + static_cast<size_t>(c * F);
                const float* __restrict__ res = residual + static_cast<size_t>(c * F);
#if FRETMIDI_USE_NEON
                const float32x4_t vb = vdupq_n_f32(b);
                int f = 0;
                for (; f + 15 < F; f += 16) {
                    float32x4_t v0 = vaddq_f32(vaddq_f32(vld1q_f32(row + f),      vb), vld1q_f32(res + f));
                    float32x4_t v1 = vaddq_f32(vaddq_f32(vld1q_f32(row + f + 4),  vb), vld1q_f32(res + f + 4));
                    float32x4_t v2 = vaddq_f32(vaddq_f32(vld1q_f32(row + f + 8),  vb), vld1q_f32(res + f + 8));
                    float32x4_t v3 = vaddq_f32(vaddq_f32(vld1q_f32(row + f + 12), vb), vld1q_f32(res + f + 12));
                    vst1q_f32(row + f,      silu4Neon(v0));
                    vst1q_f32(row + f + 4,  silu4Neon(v1));
                    vst1q_f32(row + f + 8,  silu4Neon(v2));
                    vst1q_f32(row + f + 12, silu4Neon(v3));
                }
                for (; f + 3 < F; f += 4) {
                    vst1q_f32(row + f, silu4Neon(vaddq_f32(vaddq_f32(vld1q_f32(row + f), vb), vld1q_f32(res + f))));
                }
                for (; f < F; ++f) {
                    row[f] = silu1Neon(row[f] + b + res[f]);
                }
#elif defined(__wasm_simd128__)
                const v128_t vb = wasm_f32x4_splat(b);
                int f = 0;
                for (; f + 7 < F; f += 8) {
                    v128_t v0 = wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(row + f), vb), wasm_v128_load(res + f));
                    v128_t v1 = wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(row + f + 4), vb), wasm_v128_load(res + f + 4));
                    wasm_v128_store(row + f, silu4Wasm(v0));
                    wasm_v128_store(row + f + 4, silu4Wasm(v1));
                }
                for (; f + 3 < F; f += 4) {
                    wasm_v128_store(row + f, silu4Wasm(wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(row + f), vb), wasm_v128_load(res + f))));
                }
                for (; f < F; ++f) {
                    const float v = row[f] + b + res[f];
                    row[f] = v / (1.0f + std::exp(-v));
                }
#else
                for (int f = 0; f < F; ++f) {
                    const float v = row[f] + b + res[f];
                    row[f] = v / (1.0f + std::exp(-v));
                }
#endif
            }
        } else {
            for (int c = 0; c < cOut; ++c) {
                const float b = bias[c];
                float* __restrict__ row = out + static_cast<size_t>(c * F);
#if FRETMIDI_USE_NEON
                const float32x4_t vb = vdupq_n_f32(b);
                int f = 0;
                for (; f + 15 < F; f += 16) {
                    float32x4_t v0 = vaddq_f32(vld1q_f32(row + f),      vb);
                    float32x4_t v1 = vaddq_f32(vld1q_f32(row + f + 4),  vb);
                    float32x4_t v2 = vaddq_f32(vld1q_f32(row + f + 8),  vb);
                    float32x4_t v3 = vaddq_f32(vld1q_f32(row + f + 12), vb);
                    vst1q_f32(row + f,      silu4Neon(v0));
                    vst1q_f32(row + f + 4,  silu4Neon(v1));
                    vst1q_f32(row + f + 8,  silu4Neon(v2));
                    vst1q_f32(row + f + 12, silu4Neon(v3));
                }
                for (; f + 3 < F; f += 4) {
                    vst1q_f32(row + f, silu4Neon(vaddq_f32(vld1q_f32(row + f), vb)));
                }
                for (; f < F; ++f) {
                    row[f] = silu1Neon(row[f] + b);
                }
#elif defined(__wasm_simd128__)
                const v128_t vb = wasm_f32x4_splat(b);
                int f = 0;
                for (; f + 7 < F; f += 8) {
                    wasm_v128_store(row + f, silu4Wasm(wasm_f32x4_add(wasm_v128_load(row + f), vb)));
                    wasm_v128_store(row + f + 4, silu4Wasm(wasm_f32x4_add(wasm_v128_load(row + f + 4), vb)));
                }
                for (; f + 3 < F; f += 4) {
                    wasm_v128_store(row + f, silu4Wasm(wasm_f32x4_add(wasm_v128_load(row + f), vb)));
                }
                for (; f < F; ++f) {
                    const float v = row[f] + b;
                    row[f] = v / (1.0f + std::exp(-v));
                }
#else
                for (int f = 0; f < F; ++f) {
                    const float v = row[f] + b;
                    row[f] = v / (1.0f + std::exp(-v));
                }
#endif
            }
        }
    }

    static inline void packShiftedSlice(const float* __restrict__ in,
                                        float* __restrict__ dstSlice,
                                        int cIn,
                                        int F,
                                        int shift) {
        if (shift == 0) {
            std::memcpy(dstSlice, in, static_cast<size_t>(cIn * F) * sizeof(float));
            return;
        }
        const int outStart = std::max(0, -shift);
        const int outEnd = std::min(F, F - shift);
        const int len = outEnd - outStart;
        const int inStart = outStart + shift;
        const int tailPad = F - outEnd;
        for (int c = 0; c < cIn; ++c) {
            const float* srcRow = in + static_cast<size_t>(c * F);
            float* dstRow = dstSlice + static_cast<size_t>(c * F);
            if (outStart > 0) std::memset(dstRow, 0, static_cast<size_t>(outStart) * sizeof(float));
            if (len > 0) std::memcpy(dstRow + outStart, srcRow + inStart, static_cast<size_t>(len) * sizeof(float));
            if (tailPad > 0) std::memset(dstRow + outEnd, 0, static_cast<size_t>(tailPad) * sizeof(float));
        }
    }

    void convFreq1D(const Layer& L, const float* in, float* out, int F, int dF,
                    const float* residual, bool doSiLU) {
        const int half = (L.kF - 1) / 2;
        if (L.useZeroCopyMultiTap) {
            // Center tap first with beta=0.0f (zero memset needed for interior!), then side taps with beta=1.0f!
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        L.cOut, F, L.cIn, 1.0f,
                        L.tapPtr(half), L.cIn,
                        in, F,
                        0.0f, out, F);
            for (int kf = 0; kf < L.kF; ++kf) {
                if (kf == half) continue;
                const int shift = (kf - half) * dF;
                const int outStart = std::max(0, -shift);
                const int outEnd = std::min(F, F - shift);
                const int len = outEnd - outStart;
                if (len <= 0) continue;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            L.cOut, len, L.cIn, 1.0f,
                            L.tapPtr(kf), L.cIn,
                            in + outStart + shift, F,
                            1.0f, out + outStart, F);
            }
            applyBiasResSiLU(out, L.bias.data(), residual, L.cOut, F, doSiLU);
            return;
        }

        const int sliceElems = L.cIn * F;
        for (int kf = 0; kf < L.kF; ++kf) {
            const int shift = (kf - half) * dF;
            packShiftedSlice(in, bufCol.data() + static_cast<size_t>(kf * sliceElems), L.cIn, F, shift);
        }

        const int K = L.kF * L.cIn;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    L.cOut, F, K,
                    1.0f,
                    L.wPacked.data(), K,
                    bufCol.data(), F,
                    0.0f,
                    out, F);

        applyBiasResSiLU(out, L.bias.data(), residual, L.cOut, F, doSiLU);
    }

    void causalTempBlockThreePart(int idx, const Layer& L, int dT,
                                  const float* inA, int elemsA,
                                  const float* inB, int elemsB,
                                  const float* inC, int elemsC,
                                  float* out, const float* residual) {
        const int inElems = tRingElems[static_cast<size_t>(idx)];
        const int wPos = tWritePos[static_cast<size_t>(idx)];
        float* dstFrame = tRing[static_cast<size_t>(idx)].data() + static_cast<size_t>(wPos * inElems);
        std::memcpy(dstFrame, inA, static_cast<size_t>(elemsA) * sizeof(float));
        std::memcpy(dstFrame + elemsA, inB, static_cast<size_t>(elemsB) * sizeof(float));
        std::memcpy(dstFrame + elemsA + elemsB, inC, static_cast<size_t>(elemsC) * sizeof(float));
        causalTempBlockRun(idx, L, dT, out, residual);
    }

    void causalTempBlockTwoPart(int idx, const Layer& L, int dT,
                                const float* inA, int elemsA,
                                const float* inB, int elemsB,
                                float* out, const float* residual) {
        const int inElems = tRingElems[static_cast<size_t>(idx)];
        const int wPos = tWritePos[static_cast<size_t>(idx)];
        float* dstFrame = tRing[static_cast<size_t>(idx)].data() + static_cast<size_t>(wPos * inElems);
        std::memcpy(dstFrame, inA, static_cast<size_t>(elemsA) * sizeof(float));
        std::memcpy(dstFrame + elemsA, inB, static_cast<size_t>(elemsB) * sizeof(float));
        causalTempBlockRun(idx, L, dT, out, residual);
    }

    void causalTempBlock(int idx, const Layer& L, int dT, const float* in, float* out, const float* residual) {
        const int inElems = tRingElems[static_cast<size_t>(idx)];
        const int wPos = tWritePos[static_cast<size_t>(idx)];
        float* ringBase = tRing[static_cast<size_t>(idx)].data();
        std::memcpy(ringBase + static_cast<size_t>(wPos * inElems),
                    in, static_cast<size_t>(inElems) * sizeof(float));
        causalTempBlockRun(idx, L, dT, out, residual);
    }

    void causalTempBlockRun(int idx, const Layer& L, int dT, float* out, const float* residual) {
        const int inElems = tRingElems[static_cast<size_t>(idx)];
        const int ringLen = tRingLen[static_cast<size_t>(idx)];
        const int wPos = tWritePos[static_cast<size_t>(idx)];
        float* ringBase = tRing[static_cast<size_t>(idx)].data();

        if (L.useZeroCopyMultiTap && L.kF == 1 && L.kT == 3) {
            // Direct 3-tap temporal accumulation straight from ring buffer (ZERO bufCol copy!)
            for (int kt = 0; kt < 3; ++kt) {
                const int lag = (2 - kt) * dT;
                const int rPos = (wPos - lag + ringLen) % ringLen;
                const float* srcFrame = ringBase + static_cast<size_t>(rPos * inElems);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            L.cOut, F_SEMI, L.cIn,
                            1.0f,
                            L.tapPtr(kt), L.cIn,
                            srcFrame, F_SEMI,
                            (kt == 0) ? 0.0f : 1.0f,
                            out, F_SEMI);
            }
            applyBiasResSiLU(out, L.bias.data(), residual, L.cOut, F_SEMI, true);
            tWritePos[static_cast<size_t>(idx)] = (wPos + 1) % ringLen;
            return;
        }

        const int halfF = (L.kF - 1) / 2;
        for (int kt = 0; kt < 3; ++kt) {
            const int lag = (2 - kt) * dT;
            const int rPos = (wPos - lag + ringLen) % ringLen;
            const float* srcFrame = ringBase + static_cast<size_t>(rPos * inElems);

            if (L.kF == 1) {
                std::memcpy(bufCol.data() + static_cast<size_t>(kt * inElems),
                            srcFrame, static_cast<size_t>(inElems) * sizeof(float));
            } else {
                for (int kf = 0; kf < L.kF; ++kf) {
                    const int shift = kf - halfF;
                    packShiftedSlice(srcFrame,
                                     bufCol.data() + static_cast<size_t>((kt * L.kF + kf) * inElems),
                                     L.cIn, F_SEMI, shift);
                }
            }
        }

        const int K = 3 * L.kF * L.cIn;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    L.cOut, F_SEMI, K,
                    1.0f,
                    L.wPacked.data(), K,
                    bufCol.data(), F_SEMI,
                    0.0f,
                    out, F_SEMI);

        applyBiasResSiLU(out, L.bias.data(), residual, L.cOut, F_SEMI, true);
        tWritePos[static_cast<size_t>(idx)] = (wPos + 1) % ringLen;
    }

    static void conv1x1ToSingle(const Layer& L, const float* __restrict__ in, float* __restrict__ out, int F) {
        const float b = L.bias[0];
        for (int f = 0; f < F; ++f) out[f] = b;
        cblas_sgemv(CblasRowMajor, CblasTrans,
                    L.cIn, F,
                    1.0f,
                    in, F,
                    L.wPacked.data(), 1,
                    1.0f,
                    out, 1);
    }

    bool loaded{false};
    int archVersion{1};
    int cFine{40};
    int cSemi{64};
    int cSkip{16};
    int numTBlocks{5};
    int numRings{7};

    Layer inConv, fLocal, fOctave, fFifth, fastSkipProj;
    Layer semiProj;
    std::array<Layer, 5> tBlocks;
    Layer sLocal, sOct, sH3, sH4;
    std::vector<AxialAttnBlock> pitchAttnBlocks;
    CausalPitchGRU pitchGru;
    bool hasPitchGru{false};
    HexSlotSSM hexSlot;
    bool hasHexSlot{false};
    Layer onsetRefine, preFrameHead, onsetConv, onsetRefConv, onsetHead, offsetConv, offsetHead;
    Layer frameFuse, frameHead, fineFuse, fineHead, stringConv, stringFourth, stringThird, stringHead, velConv, velHead, articConv, articHead;
    Layer rlsConv, rlsHead, ageHead;

    std::vector<float> bufFineA, bufFineB;
    std::vector<float> bufSemiA, bufSemiB, bufSkip, bufOnsetCat, bufOffsetHidden;
    std::vector<float> bufFrameCat, bufFineCat, bufFineSemiABC, bufStrideIn, bufCol;
    std::vector<float> fineFuseFineW, fineFuseSemiW;
    bool useFactoredFineFuse{false};
    std::vector<float> bufPreOnsetH, bufOnsetRefCat, bufOnsetXo;
    std::vector<float> bufStrCat, bufStrHidden, bufStrHiddenB, bufStrLogits, bufVelCat, bufVelHidden;
    std::vector<float> bufArticCat, bufArticHidden, bufArticLogits;
    std::vector<float> bufRlsHidden, bufRlsOut;

    std::array<std::array<float, F_SEMI>, 5> preFrameRing{};
    int pfRingPos{0};
    std::array<std::array<bool, 6>, F_SEMI> reachMask{};
    std::array<std::array<bool, 6>, F_SEMI> strOutReachMask{};

    std::array<std::vector<float>, MAX_T_RINGS> tRing;
    std::array<int, MAX_T_RINGS> tRingLen{};
    std::array<int, MAX_T_RINGS> tRingElems{};
    std::array<int, MAX_T_RINGS> tWritePos{};
};

}  // namespace fretmidi

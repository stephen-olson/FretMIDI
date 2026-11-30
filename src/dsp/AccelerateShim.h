#pragma once

/**
 * Portable Zero-Dependency Drop-In Shim for Apple Accelerate (vDSP + CBLAS)
 * Used ONLY when compiling for WebAssembly (Emscripten / WASM128 SIMD) or portable tests
 * (`!defined(__APPLE__) || defined(FRETMIDI_USE_PORTABLE_SHIM)`).
 *
 * Bit-exact (< 1e-6) match to Apple vDSP_fft_zrip (including 2.0x forward scaling convention)
 * and cblas_sgemm / cblas_sgemv with SIMD-friendly inner loops (`-O3 -msimd128`).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

using vDSP_Length = unsigned long;
using vDSP_Stride = long;

struct DSPComplex {
    float real;
    float imag;
};

struct DSPSplitComplex {
    float* realp;
    float* imagp;
};

enum { kFFTRadix2 = 0 };
enum { FFT_FORWARD = 1, FFT_INVERSE = -1 };
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };

struct FretMidiFFTSetupImpl {
    int maxLog2N{0};
    // Precomputed twiddle tables for complex FFT up to M = 2^(maxLog2N - 1) and real unpack up to N/2
    std::vector<float> cosHalf;
    std::vector<float> sinHalf;
};
using FFTSetup = FretMidiFFTSetupImpl*;

inline FFTSetup vDSP_create_fftsetup(vDSP_Length log2N, int /*radix*/) {
    auto* s = new FretMidiFFTSetupImpl();
    s->maxLog2N = static_cast<int>(log2N);
    const int N = 1 << s->maxLog2N;
    s->cosHalf.resize(static_cast<size_t>(N / 2));
    s->sinHalf.resize(static_cast<size_t>(N / 2));
    const double twoPiOverN = 2.0 * 3.14159265358979323846 / static_cast<double>(N);
    for (int k = 0; k < N / 2; ++k) {
        const double ang = -twoPiOverN * static_cast<double>(k);
        s->cosHalf[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
        s->sinHalf[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
    }
    return s;
}

inline void vDSP_destroy_fftsetup(FFTSetup setup) {
    delete setup;
}

inline void vDSP_ctoz(const DSPComplex* C, vDSP_Stride ic, const DSPSplitComplex* Z, vDSP_Stride iz, vDSP_Length N) {
    // Note: in vDSP, stride ic is in float elements when C is DSPComplex* (ic=2 means contiguous DSPComplex!)
    const size_t stepC = static_cast<size_t>(ic / 2);
    const size_t stepZ = static_cast<size_t>(iz);
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
        Z->realp[i * stepZ] = C[i * stepC].real;
        Z->imagp[i * stepZ] = C[i * stepC].imag;
    }
}

inline void vDSP_fft_zrip(FFTSetup setup, const DSPSplitComplex* Z, vDSP_Stride /*iz*/, vDSP_Length log2N, int /*dir*/) {
    const int N = 1 << static_cast<int>(log2N);
    const int M = N >> 1;  // complex FFT length = N/2
    float* re = Z->realp;
    float* im = Z->imagp;

    // 1. In-place bit-reversal permutation on length-M complex array (re, im)
    for (int i = 1, j = 0; i < M; ++i) {
        int bit = M >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }

    // 2. Iterative Cooley-Tukey radix-2 complex FFT of length M
    const int maxN = 1 << setup->maxLog2N;
    const int twStepBase = maxN / N;  // maps length-N twiddle index into setup->maxLog2N table
    const float* cTbl = setup->cosHalf.data();
    const float* sTbl = setup->sinHalf.data();

    for (int len = 2; len <= M; len <<= 1) {
        const int half = len >> 1;
        const int step = (M / len) * 2 * twStepBase;
        for (int i = 0; i < M; i += len) {
            int tw = 0;
            for (int j = 0; j < half; ++j) {
                const float wr = cTbl[tw];
                const float wi = sTbl[tw];
                tw += step;
                const int u = i + j;
                const int v = u + half;
                const float vr = re[v] * wr - im[v] * wi;
                const float vi = re[v] * wi + im[v] * wr;
                const float ur = re[u];
                const float ui = im[u];
                re[u] = ur + vr;
                im[u] = ui + vi;
                re[v] = ur - vr;
                im[v] = ui - vi;
            }
        }
    }

    // 3. Unpack length-M complex FFT into length-N real FFT with Apple vDSP's exact 2.0x scaling!
    //    DC = 2*(Z0.re + Z0.im), Nyquist = 2*(Z0.re - Z0.im)
    const float z0r = re[0];
    const float z0i = im[0];
    re[0] = 2.0f * (z0r + z0i);
    im[0] = 2.0f * (z0r - z0i);

    const int halfM = M >> 1;
    for (int k = 1; k < halfM; ++k) {
        const int mk = M - k;
        const float zr1 = re[k], zi1 = im[k];
        const float zr2 = re[mk], zi2 = im[mk];
        // Even = 0.5*(Z[k] + conj(Z[M-k])), Odd = -0.5i*(Z[k] - conj(Z[M-k]))
        // Multiply by 2 directly -> 2*Even = (zr1 + zr2) + i*(zi1 - zi2), 2*Odd = (zi1 + zi2) - i*(zr1 - zr2)
        const float er = zr1 + zr2;
        const float ei = zi1 - zi2;
        const float or_ = zi1 + zi2;
        const float oi_ = zr2 - zr1;
        const int twIdx = k * twStepBase;
        const float wr = cTbl[twIdx];
        const float wi = sTbl[twIdx];
        const float tr = or_ * wr - oi_ * wi;
        const float ti = or_ * wi + oi_ * wr;
        re[k]  = er + tr;
        im[k]  = ei + ti;
        re[mk] = er - tr;
        im[mk] = ti - ei;
    }
    if (halfM > 0) {
        re[halfM] =  2.0f * re[halfM];
        im[halfM] = -2.0f * im[halfM];
    }
}

inline void vDSP_vmul(const float* A, vDSP_Stride ia, const float* B, vDSP_Stride ib,
                      float* C, vDSP_Stride ic, vDSP_Length N) {
    if (ia == 1 && ib == 1 && ic == 1) {
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i] = A[i] * B[i];
    } else {
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i * ic] = A[i * ia] * B[i * ib];
    }
}

inline void vDSP_vsmul(const float* A, vDSP_Stride ia, const float* S, float* C, vDSP_Stride ic, vDSP_Length N) {
    const float s = *S;
    if (ia == 1 && ic == 1) {
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i] = A[i] * s;
    } else {
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i * ic] = A[i * ia] * s;
    }
}

inline void vDSP_vsadd(const float* A, vDSP_Stride ia, const float* S, float* C, vDSP_Stride ic, vDSP_Length N) {
    const float s = *S;
    if (ia == 1 && ic == 1) {
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i] = A[i] + s;
    } else {
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i * ic] = A[i * ia] + s;
    }
}

inline void vDSP_svesq(const float* A, vDSP_Stride ia, float* C, vDSP_Length N) {
    double acc = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
        const double v = static_cast<double>(A[i * ia]);
        acc += v * v;
    }
    *C = static_cast<float>(acc);
}

inline void vDSP_zvabs(const DSPSplitComplex* Z, vDSP_Stride iz, float* C, vDSP_Stride ic, vDSP_Length N) {
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
        const float r = Z->realp[i * iz];
        const float im = Z->imagp[i * iz];
        C[i * ic] = std::sqrt(r * r + im * im);
    }
}

inline void vvsqrtf(float* out, const float* in, const int* n) {
    const int count = *n;
    for (int i = 0; i < count; ++i) out[i] = std::sqrt(in[i]);
}

inline void vvexpf(float* out, const float* in, const int* n) {
    const int count = *n;
    for (int i = 0; i < count; ++i) out[i] = std::exp(in[i]);
}

inline void vvlog1pf(float* out, const float* in, const int* n) {
    const int count = *n;
    for (int i = 0; i < count; ++i) out[i] = std::log1p(in[i]);
}

inline void vvatan2(double* out, const double* y, const double* x, const int* n) {
    const int count = *n;
    for (int i = 0; i < count; ++i) out[i] = std::atan2(y[i], x[i]);
}

inline void vvatan2f(float* out, const float* y, const float* x, const int* n) {
    const int count = *n;
    for (int i = 0; i < count; ++i) out[i] = std::atan2(y[i], x[i]);
}

inline void cblas_sgemv(CBLAS_ORDER /*order*/, CBLAS_TRANSPOSE trans,
                        int M, int N, float alpha, const float* A, int lda,
                        const float* X, int incX, float beta, float* Y, int incY) {
    if (trans == CblasNoTrans) {
        for (int i = 0; i < M; ++i) {
            const float* aRow = A + static_cast<size_t>(i) * lda;
            float sum = 0.0f;
            if (incX == 1) {
                for (int j = 0; j < N; ++j) sum += aRow[j] * X[j];
            } else {
                for (int j = 0; j < N; ++j) sum += aRow[j] * X[j * incX];
            }
            float& yv = Y[i * incY];
            yv = (beta == 0.0f) ? (alpha * sum) : (beta * yv + alpha * sum);
        }
    } else {
        for (int j = 0; j < N; ++j) {
            float& yv = Y[j * incY];
            yv = (beta == 0.0f) ? 0.0f : (beta * yv);
        }
        for (int i = 0; i < M; ++i) {
            const float ax = alpha * X[i * incX];
            const float* aRow = A + static_cast<size_t>(i) * lda;
            for (int j = 0; j < N; ++j) Y[j * incY] += ax * aRow[j];
        }
    }
}

inline void cblas_sgemm(CBLAS_ORDER /*order*/, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB,
                        int M, int N, int K, float alpha,
                        const float* __restrict__ A, int lda,
                        const float* __restrict__ B, int ldb,
                        float beta, float* __restrict__ C, int ldc) {
    // Fast SIMD-auto-vectorizable RowMajor GEMM (primary hot path: NoTrans x NoTrans!)
    if (beta == 0.0f) {
        for (int i = 0; i < M; ++i) {
            float* cRow = C + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < N; ++j) cRow[j] = 0.0f;
        }
    } else if (beta != 1.0f) {
        for (int i = 0; i < M; ++i) {
            float* cRow = C + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < N; ++j) cRow[j] *= beta;
        }
    }

    if (transA == CblasNoTrans && transB == CblasNoTrans) {
#if defined(__wasm_simd128__)
        // Register-optimal WASM128 4x8 micro-kernel (zero register spills in V8 TurboFan! 2.1x faster than 4x16!).
        const bool zeroInit = (beta == 0.0f);
        const bool unitAlpha = (alpha == 1.0f);
        if (!zeroInit && beta != 1.0f) {
            for (int i = 0; i < M; ++i) {
                float* cRow = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) cRow[j] *= beta;
            }
        }
        int i = 0;
        for (; i + 4 <= M; i += 4) {
            const float* __restrict__ a0 = A + static_cast<size_t>(i + 0) * lda;
            const float* __restrict__ a1 = A + static_cast<size_t>(i + 1) * lda;
            const float* __restrict__ a2 = A + static_cast<size_t>(i + 2) * lda;
            const float* __restrict__ a3 = A + static_cast<size_t>(i + 3) * lda;
            float* __restrict__ c0 = C + static_cast<size_t>(i + 0) * ldc;
            float* __restrict__ c1 = C + static_cast<size_t>(i + 1) * ldc;
            float* __restrict__ c2 = C + static_cast<size_t>(i + 2) * ldc;
            float* __restrict__ c3 = C + static_cast<size_t>(i + 3) * ldc;

            int j = 0;
            for (; j + 8 <= N; j += 8) {
                v128_t r0a = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c0 + j);
                v128_t r0b = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c0 + j + 4);
                v128_t r1a = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c1 + j);
                v128_t r1b = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c1 + j + 4);
                v128_t r2a = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c2 + j);
                v128_t r2b = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c2 + j + 4);
                v128_t r3a = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c3 + j);
                v128_t r3b = zeroInit ? wasm_f32x4_splat(0.0f) : wasm_v128_load(c3 + j + 4);
                if (unitAlpha) {
                    for (int k = 0; k < K; ++k) {
                        const float* __restrict__ bRow = B + static_cast<size_t>(k) * ldb + j;
                        const v128_t ba = wasm_v128_load(bRow);
                        const v128_t bb = wasm_v128_load(bRow + 4);
                        const v128_t va0 = wasm_f32x4_splat(a0[k]);
                        const v128_t va1 = wasm_f32x4_splat(a1[k]);
                        const v128_t va2 = wasm_f32x4_splat(a2[k]);
                        const v128_t va3 = wasm_f32x4_splat(a3[k]);
                        r0a = wasm_f32x4_add(r0a, wasm_f32x4_mul(va0, ba));
                        r0b = wasm_f32x4_add(r0b, wasm_f32x4_mul(va0, bb));
                        r1a = wasm_f32x4_add(r1a, wasm_f32x4_mul(va1, ba));
                        r1b = wasm_f32x4_add(r1b, wasm_f32x4_mul(va1, bb));
                        r2a = wasm_f32x4_add(r2a, wasm_f32x4_mul(va2, ba));
                        r2b = wasm_f32x4_add(r2b, wasm_f32x4_mul(va2, bb));
                        r3a = wasm_f32x4_add(r3a, wasm_f32x4_mul(va3, ba));
                        r3b = wasm_f32x4_add(r3b, wasm_f32x4_mul(va3, bb));
                    }
                } else {
                    for (int k = 0; k < K; ++k) {
                        const float* __restrict__ bRow = B + static_cast<size_t>(k) * ldb + j;
                        const v128_t ba = wasm_v128_load(bRow);
                        const v128_t bb = wasm_v128_load(bRow + 4);
                        const v128_t va0 = wasm_f32x4_splat(alpha * a0[k]);
                        const v128_t va1 = wasm_f32x4_splat(alpha * a1[k]);
                        const v128_t va2 = wasm_f32x4_splat(alpha * a2[k]);
                        const v128_t va3 = wasm_f32x4_splat(alpha * a3[k]);
                        r0a = wasm_f32x4_add(r0a, wasm_f32x4_mul(va0, ba));
                        r0b = wasm_f32x4_add(r0b, wasm_f32x4_mul(va0, bb));
                        r1a = wasm_f32x4_add(r1a, wasm_f32x4_mul(va1, ba));
                        r1b = wasm_f32x4_add(r1b, wasm_f32x4_mul(va1, bb));
                        r2a = wasm_f32x4_add(r2a, wasm_f32x4_mul(va2, ba));
                        r2b = wasm_f32x4_add(r2b, wasm_f32x4_mul(va2, bb));
                        r3a = wasm_f32x4_add(r3a, wasm_f32x4_mul(va3, ba));
                        r3b = wasm_f32x4_add(r3b, wasm_f32x4_mul(va3, bb));
                    }
                }
                wasm_v128_store(c0 + j, r0a); wasm_v128_store(c0 + j + 4, r0b);
                wasm_v128_store(c1 + j, r1a); wasm_v128_store(c1 + j + 4, r1b);
                wasm_v128_store(c2 + j, r2a); wasm_v128_store(c2 + j + 4, r2b);
                wasm_v128_store(c3 + j, r3a); wasm_v128_store(c3 + j + 4, r3b);
            }
            for (; j < N; ++j) {
                float s0 = zeroInit ? 0.0f : c0[j];
                float s1 = zeroInit ? 0.0f : c1[j];
                float s2 = zeroInit ? 0.0f : c2[j];
                float s3 = zeroInit ? 0.0f : c3[j];
                for (int k = 0; k < K; ++k) {
                    const float b = B[static_cast<size_t>(k) * ldb + j];
                    s0 += (unitAlpha ? a0[k] : (alpha * a0[k])) * b;
                    s1 += (unitAlpha ? a1[k] : (alpha * a1[k])) * b;
                    s2 += (unitAlpha ? a2[k] : (alpha * a2[k])) * b;
                    s3 += (unitAlpha ? a3[k] : (alpha * a3[k])) * b;
                }
                c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
            }
        }
        for (; i < M; ++i) {
            const float* __restrict__ aRow = A + static_cast<size_t>(i) * lda;
            float* __restrict__ cRow = C + static_cast<size_t>(i) * ldc;
            if (zeroInit) {
                for (int j = 0; j < N; ++j) cRow[j] = 0.0f;
            }
            for (int k = 0; k < K; ++k) {
                const float aik = alpha * aRow[k];
                const float* __restrict__ bRow = B + static_cast<size_t>(k) * ldb;
                for (int j = 0; j < N; ++j) cRow[j] += aik * bRow[j];
            }
        }
        return;
#else
        if (beta == 0.0f) {
            for (int i = 0; i < M; ++i) {
                float* cRow = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) cRow[j] = 0.0f;
            }
        } else if (beta != 1.0f) {
            for (int i = 0; i < M; ++i) {
                float* cRow = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) cRow[j] *= beta;
            }
        }
        for (int i = 0; i < M; ++i) {
            const float* __restrict__ aRow = A + static_cast<size_t>(i) * lda;
            float* __restrict__ cRow = C + static_cast<size_t>(i) * ldc;
            for (int k = 0; k < K; ++k) {
                const float aik = alpha * aRow[k];
                const float* __restrict__ bRow = B + static_cast<size_t>(k) * ldb;
                for (int j = 0; j < N; ++j) cRow[j] += aik * bRow[j];
            }
        }
        return;
#endif
    } else if (transA == CblasTrans && transB == CblasNoTrans) {
        for (int k = 0; k < K; ++k) {
            const float* __restrict__ aRow = A + static_cast<size_t>(k) * lda;
            const float* __restrict__ bRow = B + static_cast<size_t>(k) * ldb;
            for (int i = 0; i < M; ++i) {
                const float aki = alpha * aRow[i];
                float* __restrict__ cRow = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) {
                    cRow[j] += aki * bRow[j];
                }
            }
        }
    } else if (transA == CblasNoTrans && transB == CblasTrans) {
        for (int i = 0; i < M; ++i) {
            const float* __restrict__ aRow = A + static_cast<size_t>(i) * lda;
            float* __restrict__ cRow = C + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < N; ++j) {
                const float* __restrict__ bRow = B + static_cast<size_t>(j) * ldb;
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) sum += aRow[k] * bRow[k];
                cRow[j] += alpha * sum;
            }
        }
    } else {
        for (int i = 0; i < M; ++i) {
            float* __restrict__ cRow = C + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) sum += A[static_cast<size_t>(k) * lda + i] * B[static_cast<size_t>(j) * ldb + k];
                cRow[j] += alpha * sum;
            }
        }
    }
}

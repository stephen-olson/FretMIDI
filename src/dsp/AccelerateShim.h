#pragma once

// Portable zero-dependency drop-in shim for Apple Accelerate (vDSP + CBLAS) on Emscripten WASM128.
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

struct DSPComplex { float real, imag; };
struct DSPSplitComplex { float *realp, *imagp; };

enum { kFFTRadix2 = 0 };
enum { FFT_FORWARD = 1, FFT_INVERSE = -1 };
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };

struct FretMidiFFTSetupImpl { int maxLog2N{0}; std::vector<float> cosHalf, sinHalf; };
using FFTSetup = FretMidiFFTSetupImpl*;

inline FFTSetup vDSP_create_fftsetup(vDSP_Length log2N, int) {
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

inline void vDSP_destroy_fftsetup(FFTSetup setup) { delete setup; }

inline void vDSP_ctoz(const DSPComplex* C, vDSP_Stride ic, const DSPSplitComplex* Z, vDSP_Stride iz, vDSP_Length N) {
    const size_t stepC = static_cast<size_t>(ic / 2), stepZ = static_cast<size_t>(iz);
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) { Z->realp[i * stepZ] = C[i * stepC].real; Z->imagp[i * stepZ] = C[i * stepC].imag; }
}

inline void vDSP_fft_zrip(FFTSetup setup, const DSPSplitComplex* Z, vDSP_Stride, vDSP_Length log2N, int) {
    const int N = 1 << static_cast<int>(log2N), M = N >> 1;
    float *re = Z->realp, *im = Z->imagp;
    for (int i = 1, j = 0; i < M; ++i) {
        int bit = M >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    const int twStepBase = (1 << setup->maxLog2N) / N;
    const float *cTbl = setup->cosHalf.data(), *sTbl = setup->sinHalf.data();
    for (int len = 2; len <= M; len <<= 1) {
        const int half = len >> 1, step = (M / len) * 2 * twStepBase;
        for (int i = 0; i < M; i += len) {
            for (int j = 0, tw = 0; j < half; ++j, tw += step) {
                const float wr = cTbl[tw], wi = sTbl[tw];
                const int u = i + j, v = u + half;
                const float vr = re[v] * wr - im[v] * wi, vi = re[v] * wi + im[v] * wr, ur = re[u], ui = im[u];
                re[u] = ur + vr; im[u] = ui + vi; re[v] = ur - vr; im[v] = ui - vi;
            }
        }
    }
    const float z0r = re[0], z0i = im[0];
    re[0] = 2.0f * (z0r + z0i); im[0] = 2.0f * (z0r - z0i);
    const int halfM = M >> 1;
    for (int k = 1; k < halfM; ++k) {
        const int mk = M - k, twIdx = k * twStepBase;
        const float zr1 = re[k], zi1 = im[k], zr2 = re[mk], zi2 = im[mk];
        const float er = zr1 + zr2, ei = zi1 - zi2, or_ = zi1 + zi2, oi_ = zr2 - zr1;
        const float tr = or_ * cTbl[twIdx] - oi_ * sTbl[twIdx], ti = or_ * sTbl[twIdx] + oi_ * cTbl[twIdx];
        re[k] = er + tr; im[k] = ei + ti; re[mk] = er - tr; im[mk] = ti - ei;
    }
    if (halfM > 0) { re[halfM] *= 2.0f; im[halfM] *= -2.0f; }
}

inline void vDSP_vmul(const float* A, vDSP_Stride ia, const float* B, vDSP_Stride ib, float* C, vDSP_Stride ic, vDSP_Length N) {
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i * ic] = A[i * ia] * B[i * ib];
}
inline void vDSP_vsmul(const float* A, vDSP_Stride ia, const float* S, float* C, vDSP_Stride ic, vDSP_Length N) {
    const float s = *S; for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i * ic] = A[i * ia] * s;
}
inline void vDSP_vsadd(const float* A, vDSP_Stride ia, const float* S, float* C, vDSP_Stride ic, vDSP_Length N) {
    const float s = *S; for (size_t i = 0; i < static_cast<size_t>(N); ++i) C[i * ic] = A[i * ia] + s;
}
inline void vDSP_svesq(const float* A, vDSP_Stride ia, float* C, vDSP_Length N) {
    double acc = 0.0; for (size_t i = 0; i < static_cast<size_t>(N); ++i) { const double v = A[i * ia]; acc += v * v; } *C = static_cast<float>(acc);
}
inline void vDSP_zvabs(const DSPSplitComplex* Z, vDSP_Stride iz, float* C, vDSP_Stride ic, vDSP_Length N) {
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) { const float r = Z->realp[i * iz], im = Z->imagp[i * iz]; C[i * ic] = std::sqrt(r * r + im * im); }
}
inline void vvsqrtf(float* out, const float* in, const int* n) { for (int i = 0; i < *n; ++i) out[i] = std::sqrt(in[i]); }
inline void vvexpf(float* out, const float* in, const int* n)  { for (int i = 0; i < *n; ++i) out[i] = std::exp(in[i]); }
inline void vvlog1pf(float* out, const float* in, const int* n){ for (int i = 0; i < *n; ++i) out[i] = std::log1p(in[i]); }
inline void vvatan2(double* out, const double* y, const double* x, const int* n) { for (int i = 0; i < *n; ++i) out[i] = std::atan2(y[i], x[i]); }

inline void cblas_sgemv(CBLAS_ORDER, CBLAS_TRANSPOSE trans, int M, int N, float alpha, const float* A, int lda,
                        const float* X, int incX, float beta, float* Y, int incY) {
    const int outN = (trans == CblasNoTrans) ? M : N;
    if (beta == 0.0f) for (int i = 0; i < outN; ++i) Y[i * incY] = 0.0f;
    else if (beta != 1.0f) for (int i = 0; i < outN; ++i) Y[i * incY] *= beta;
    if (trans == CblasNoTrans) {
        for (int i = 0; i < M; ++i) {
            const float* aRow = A + static_cast<size_t>(i) * lda;
            float sum = 0.0f;
            for (int j = 0; j < N; ++j) sum += aRow[j] * X[j * incX];
            Y[i * incY] += alpha * sum;
        }
    } else {
        for (int i = 0; i < M; ++i) {
            const float ax = alpha * X[i * incX];
            const float* aRow = A + static_cast<size_t>(i) * lda;
            for (int j = 0; j < N; ++j) Y[j * incY] += ax * aRow[j];
        }
    }
}

inline void cblas_sgemm(CBLAS_ORDER, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB,
                        int M, int N, int K, float alpha,
                        const float* __restrict__ A, int lda, const float* __restrict__ B, int ldb,
                        float beta, float* __restrict__ C, int ldc) {
    for (int i = 0; i < M; ++i) {
        float* cRow = C + static_cast<size_t>(i) * ldc;
        if (beta == 0.0f) std::fill_n(cRow, N, 0.0f);
        else if (beta != 1.0f) for (int j = 0; j < N; ++j) cRow[j] *= beta;
    }
    if (transA == CblasNoTrans && transB == CblasNoTrans) {
        for (int i = 0; i < M; ++i) {
            const float* aRow = A + static_cast<size_t>(i) * lda;
            float* cRow = C + static_cast<size_t>(i) * ldc;
            for (int k = 0; k < K; ++k) {
                const float aik = alpha * aRow[k];
                const float* bRow = B + static_cast<size_t>(k) * ldb;
                int j = 0;
#if defined(__wasm_simd128__)
                const v128_t va = wasm_f32x4_splat(aik);
                for (; j + 4 <= N; j += 4)
                    wasm_v128_store(cRow + j, wasm_f32x4_add(wasm_v128_load(cRow + j), wasm_f32x4_mul(va, wasm_v128_load(bRow + j))));
#endif
                for (; j < N; ++j) cRow[j] += aik * bRow[j];
            }
        }
    } else if (transA == CblasTrans && transB == CblasNoTrans) {
        for (int k = 0; k < K; ++k) {
            const float *aRow = A + static_cast<size_t>(k) * lda, *bRow = B + static_cast<size_t>(k) * ldb;
            for (int i = 0; i < M; ++i) {
                const float aki = alpha * aRow[i];
                float* cRow = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) cRow[j] += aki * bRow[j];
            }
        }
    } else if (transA == CblasNoTrans && transB == CblasTrans) {
        for (int i = 0; i < M; ++i) {
            const float* aRow = A + static_cast<size_t>(i) * lda;
            float* cRow = C + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < N; ++j) {
                const float* bRow = B + static_cast<size_t>(j) * ldb;
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) sum += aRow[k] * bRow[k];
                cRow[j] += alpha * sum;
            }
        }
    }
}

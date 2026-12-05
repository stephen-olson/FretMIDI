/*
 * Bit-exact IEEE-754 float32 C99 accelerator for CausalFrontendV7 inner loops.
 * Eliminates Python per-frame loop overhead in:
 *   1. complex_rls_pos_innov_c  (Complex-Domain RLS Kalman Innovation, 5 calls/chunk)
 *   2. subband_env_c            (3-band attack/release AGC envelopes)
 *   3. pcen_smooth_c            (Causal 1-pole PCEN smoother)
 *
 * Compiled on-demand with `cc -O3 -shared -fPIC` (macOS & Colab Linux).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

void subband_env_c(
    const float* b_lo, const float* b_mid, const float* b_hi,
    float* env_lo, float* env_mid, float* env_hi,
    int T, float alpha_a, float alpha_r
) {
    float s_lo = 0.0f, s_mid = 0.0f, s_hi = 0.0f;
    for (int t = 0; t < T; ++t) {
        float rl = b_lo[t];
        float rm = b_mid[t];
        float rh = b_hi[t];
        s_lo  = s_lo  + (rl > s_lo  ? alpha_a : alpha_r) * (rl - s_lo);
        s_mid = s_mid + (rm > s_mid ? alpha_a : alpha_r) * (rm - s_mid);
        s_hi  = s_hi  + (rh > s_hi  ? alpha_a : alpha_r) * (rh - s_hi);
        env_lo[t]  = s_lo;
        env_mid[t] = s_mid;
        env_hi[t]  = s_hi;
    }
}

void pcen_smooth_c(
    const float* m_in, float* m_out,
    int T, int C, float keep_w, float new_w
) {
    if (T <= 0 || C <= 0) return;
    /* t = 0: prev = 0 */
    for (int c = 0; c < C; ++c) {
        m_out[c] = new_w * m_in[c];
    }
    for (int t = 1; t < T; ++t) {
        const float* prev = m_out + (size_t)(t - 1) * (size_t)C;
        const float* cur  = m_in  + (size_t)t * (size_t)C;
        float* dst        = m_out + (size_t)t * (size_t)C;
        for (int c = 0; c < C; ++c) {
            dst[c] = keep_w * prev[c] + new_w * cur[c];
        }
    }
}

void complex_rls_pos_innov_c(
    const float* z_re, const float* z_im, float* out,
    int T, int K,
    float lam, float eps_r0, float floor_v, float rmax
) {
    if (T <= 0 || K <= 0) return;
    memset(out, 0, (size_t)K * sizeof(float));
    if (T <= 1) return;

    const float one_m_lam = 1.0f - lam;
    const float eps_zhm = 1e-8f;
    const float eps_ep = 1e-12f;
    const float rmax_sq = rmax * rmax;

    float* buf = (float*)calloc((size_t)K * 5u, sizeof(float));
    if (!buf) return;
    float* r1r = buf;
    float* r1i = buf + K;
    float* r0  = buf + 2 * K;
    float* pr  = buf + 3 * K;
    float* pi  = buf + 4 * K;

    memcpy(pr, z_re, (size_t)K * sizeof(float));
    memcpy(pi, z_im, (size_t)K * sizeof(float));

    for (int t = 1; t < T; ++t) {
        const float* zr_row = z_re + (size_t)t * (size_t)K;
        const float* zi_row = z_im + (size_t)t * (size_t)K;
        float* out_row      = out  + (size_t)t * (size_t)K;

        for (int k = 0; k < K; ++k) {
            float zr = zr_row[k];
            float zi = zi_row[k];
            float r0k = r0[k];
            float inv_r0 = 1.0f / (r0k + eps_r0);
            float ar = r1r[k] * inv_r0;
            float ai = r1i[k] * inv_r0;
            float a_sq = ar * ar + ai * ai;
            if (a_sq > rmax_sq) {
                float sc = rmax / sqrtf(a_sq + eps_ep);
                ar *= sc;
                ai *= sc;
            }

            float prk = pr[k];
            float pik = pi[k];
            float zhr = ar * prk - ai * pik;
            float zhi = ar * pik + ai * prk;
            float er = zr - zhr;
            float ei = zi - zhi;
            float e_sq = er * er + ei * ei;
            float zhm = sqrtf(zhr * zhr + zhi * zhi) + eps_zhm;
            float proj = (er * zhr + ei * zhi) / zhm;
            float orth_sq = e_sq - proj * proj;
            if (orth_sq < 0.0f) orth_sq = 0.0f;
            float pos_p = proj > 0.0f ? proj : 0.0f;
            float ep = sqrtf(orth_sq + pos_p * pos_p + eps_ep);
            float denom = sqrtf(r0k + eps_r0) + floor_v;
            out_row[k] = log1pf(ep / denom);

            float c_re = zr * prk + zi * pik;
            float c_im = zi * prk - zr * pik;
            r1r[k] = lam * r1r[k] + one_m_lam * c_re;
            r1i[k] = lam * r1i[k] + one_m_lam * c_im;
            r0[k]  = lam * r0k    + one_m_lam * (prk * prk + pik * pik);
            pr[k]  = zr;
            pi[k]  = zi;
        }
    }
    free(buf);
}

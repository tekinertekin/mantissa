/* INT8 dense layers. Four rows at a time over the dot-product instruction of ARMv8.2,
 * which adds sixteen products of bytes per vector; elsewhere a plain loop. */
#include "int8.h"
#include "config.h"
#include "pool.h"
#include "sme.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

/* 127 * 127 * 2^16 < 2^31: this many products fit in 32 bits */
#define CHUNK 65536

/* Codes of n floats and their scale. */
static float quantize(const float *restrict v, int8_t *restrict code, int n) {
    uint32_t peak = 0;                     /* as bits: ordered like magnitudes, nan on top */
    for (int i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &v[i], sizeof bits);
        bits &= 0x7FFFFFFFu;
        peak = bits > peak ? bits : peak;
    }
    float most;
    memcpy(&most, &peak, sizeof most);
    if (!isfinite(most) || most < 1e-36f) {          /* 127 / most must be finite */
        memset(code, 0, (size_t)n);
        return isfinite(most) ? 0.0f : NAN;
    }
    const float per = 127.0f / most;
    for (int i = 0; i < n; i++) {
        const float c = v[i] * per;
        code[i] = (int8_t)(int)(c + (c < 0.0f ? -0.5f : 0.5f));
    }
    return most / 127.0f;
}

void tk_int8_quantize(const float *restrict src, int8_t *restrict dst,
                      float *restrict scales, int rows, int n) {
    for (int r = 0; r < rows; r++)
        scales[r] = quantize(src + (size_t)r * n, dst + (size_t)r * n, n);
}

static int32_t dot(const int8_t *restrict w, const int8_t *restrict x, int n) {
    int32_t s = 0;
    int i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a = vdupq_n_s32(0);
    for (; i + 16 <= n; i += 16) a = vdotq_s32(a, vld1q_s8(w + i), vld1q_s8(x + i));
    s = vaddvq_s32(a);
#endif
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

/* sums[k] = row k of W times x, for four rows of length `row` */
static void dot4(const int8_t *restrict W, size_t row, const int8_t *restrict x, int n,
                 int32_t *restrict sums) {
    int i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a[4], b[4];
    for (int k = 0; k < 4; k++) a[k] = b[k] = vdupq_n_s32(0);
    for (; i + 32 <= n; i += 32) {
        const int8x16_t x0 = vld1q_s8(x + i), x1 = vld1q_s8(x + i + 16);
        for (int k = 0; k < 4; k++) {
            a[k] = vdotq_s32(a[k], vld1q_s8(W + k * row + i), x0);
            b[k] = vdotq_s32(b[k], vld1q_s8(W + k * row + i + 16), x1);
        }
    }
    for (int k = 0; k < 4; k++) sums[k] = vaddvq_s32(vaddq_s32(a[k], b[k]));
#else
    memset(sums, 0, 4 * sizeof *sums);
#endif
    for (int k = 0; k < 4; k++) sums[k] += dot(W + k * row + i, x + i, n - i);
}

typedef struct {
    const int8_t *W, *x;
    float *y;
    int in_dim;
} int8_ctx;

/* y = W x for rows o0 to o1 */
static void rows_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const int8_ctx *c = p;
    const size_t row = (size_t)c->in_dim;
    memset(c->y + o0, 0, (size_t)(o1 - o0) * sizeof *c->y);
    for (int o = o0, rows; o < o1; o += rows) {
        rows = o + 4 <= o1 ? 4 : 1;
        for (int at = 0; at < c->in_dim; at += CHUNK) {
            const int n = c->in_dim - at < CHUNK ? c->in_dim - at : CHUNK;
            const int8_t *W = c->W + o * row + at;
            int32_t sums[4];
            if (rows == 4) dot4(W, row, c->x + at, n, sums);
            else           sums[0] = dot(W, c->x + at, n);
            for (int k = 0; k < rows; k++) c->y[o + k] += (float)sums[k];
        }
    }
}

int tk_int8_linear_forward(const int8_t *restrict W, const float *restrict scales,
                           const float *restrict x, const float *restrict bias,
                           float *restrict y, int out_dim, int in_dim,
                           tk_activation_t act) {
    if (out_dim <= 0) return 1;
    int8_t *code = malloc(in_dim > 0 ? (size_t)in_dim : 1);
    if (!code) return 0;
    const float x_scale = quantize(x, code, in_dim);
    if (!tk_sme_matvec_i8(W, code, y, out_dim, in_dim)) {
        int8_ctx c = { W, code, y, in_dim };
        /* a product of bytes takes about a quarter of the time the thresholds are made for */
        const int T = tk_threads_for((size_t)out_dim * in_dim / 4, TK_MT_FULL_GEMV);
        if (T > 1) tk_parallel_for_n(out_dim, 4, T, rows_worker, &c);
        else       rows_worker(&c, 0, out_dim, 0);
    }
    free(code);
    for (int o = 0; o < out_dim; o++) y[o] = y[o] * scales[o] * x_scale;
    for (int o = 0; bias && o < out_dim; o++) y[o] += bias[o];
    tk_activate(y, out_dim, act);
    return 1;
}

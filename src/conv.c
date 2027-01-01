#include "conv.h"
#include "dtypes.h"
#include "pool.h"
#include "sme.h"
#include "internal/linear.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__aarch64__)
#include <arm_neon.h>   /* f32 dot4 kernel in tk__dot4_f32 */
#endif

/* CNN primitives, pure float32 (no storage-dtype quantization on this path).
 *
 * Convolution is im2col + GEMM (Chellapilla et al., 2006, "High Performance
 * Convolutional Neural Networks for Document Processing"): each sample's
 * input is unrolled into a patch matrix so the conv becomes the dense-layer
 * dot-product sweep ops.c is built around. The patch matrix is heap scratch
 * allocated ONCE per call and reused across the batch loop -- materializing
 * im2col for the whole batch at once would multiply the footprint by n for
 * no speed win. Threading is across batch samples (one scratch slice per
 * worker), gated on TK_MT_MIN_WORK like ops.c; backward's batch-summed dK/db
 * use per-worker partials, the tk_linear_backward reduction pattern. If
 * scratch allocation fails, direct (no-scratch) loops keep the result exact. */

int tk_conv2d_out_dim(int in, int k, int stride, int pad) {
    if (in <= 0 || k <= 0 || stride <= 0 || pad < 0) return 0;
    /* Test the fit before dividing: C truncates toward zero, so a window up to
     * stride-1 larger than the input would otherwise report one output. */
    const int span = in + 2 * pad - k;
    return span < 0 ? 0 : span / stride + 1;
}

/* Unroll one sample into patch rows: cols is (oh*ow) x (in_c*kh*kw),
 * row-major, out-of-image taps zero-filled. */
static void im2col(const float *restrict x, float *restrict cols,
                   int in_c, int in_h, int in_w, int kh, int kw,
                   int stride, int pad, int oh, int ow) {
    float *restrict col = cols;
    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            const int iy0 = oy * stride - pad, ix0 = ox * stride - pad;
            /* One interior test per patch: when the whole patch is in-bounds
             * (every pad==0 patch, and interior patches under padding) the copy
             * is branch-free and vectorizes. Same c->ky->kx write order and
             * values as the checked path, so the packed columns are bit-identical. */
            const int interior = (iy0 >= 0 && iy0 + kh <= in_h &&
                                  ix0 >= 0 && ix0 + kw <= in_w);
            if (interior) {
                for (int c = 0; c < in_c; c++) {
                    const float *restrict plane = x + (size_t)c * in_h * in_w;
                    for (int ky = 0; ky < kh; ky++) {
                        const float *restrict row =
                            plane + (size_t)(iy0 + ky) * in_w + ix0;
                        for (int kx = 0; kx < kw; kx++) *col++ = row[kx];
                    }
                }
            } else {
                for (int c = 0; c < in_c; c++) {
                    const float *restrict plane = x + (size_t)c * in_h * in_w;
                    for (int ky = 0; ky < kh; ky++) {
                        const int iy = iy0 + ky;
                        if (iy < 0 || iy >= in_h) {
                            for (int kx = 0; kx < kw; kx++) *col++ = 0.0f;
                            continue;
                        }
                        const float *restrict row = plane + (size_t)iy * in_w;
                        for (int kx = 0; kx < kw; kx++) {
                            const int ix = ix0 + kx;
                            *col++ = (ix >= 0 && ix < in_w) ? row[ix] : 0.0f;
                        }
                    }
                }
            }
        }
    }
}

/* Four f32 dot products: 4 contiguous rows of W against one x, so each x
 * load feeds four independent FMA chains -- the tk__dot4 register-blocking
 * recipe from ops.c, f32-only (this family never quantizes). NEON is arm64
 * baseline; two accumulator chains per row cover FMA latency. Other targets
 * take the portable loop. Measured (M4, VGG-block GEMM, 64 x 1024 x 576):
 * 8.5 GFLOP/s single-row scalar -> 13.8 pure-C 4-row -> 63.4 with NEON. */
static void tk__dot4_f32(const float *restrict W, int in,
                         const float *restrict x, float *restrict out) {
    const float *restrict w0 = W, *restrict w1 = W + in,
                *restrict w2 = W + 2 * in, *restrict w3 = W + 3 * in;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (; i + 8 <= in; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), x0); b0 = vfmaq_f32(b0, vld1q_f32(w0 + i + 4), x1);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), x0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + i + 4), x1);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), x0); b2 = vfmaq_f32(b2, vld1q_f32(w2 + i + 4), x1);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), x0); b3 = vfmaq_f32(b3, vld1q_f32(w3 + i + 4), x1);
    }
    s0 = vaddvq_f32(vaddq_f32(a0, b0)); s1 = vaddvq_f32(vaddq_f32(a1, b1));
    s2 = vaddvq_f32(vaddq_f32(a2, b2)); s3 = vaddvq_f32(vaddq_f32(a3, b3));
#endif
    for (; i < in; i++) {
        const float xi = x[i];
        s0 += w0[i] * xi; s1 += w1[i] * xi;
        s2 += w2[i] * xi; s3 += w3[i] * xi;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

#if defined(__aarch64__)
/* The same four rows against two samples at once. Each of the eight dot products
 * keeps tk__dot4_f32's own pair of accumulators and its tail, so the bits are
 * the same; what changes is that a load of W now feeds two samples, and sixteen
 * chains are in flight where there were eight. */
static void tk__dot4x2_f32(const float *restrict W, int in,
                           const float *restrict x, const float *restrict y,
                           float *restrict outx, float *restrict outy) {
    const float *restrict w0 = W, *restrict w1 = W + in,
                *restrict w2 = W + 2 * in, *restrict w3 = W + 3 * in;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    float32x4_t c0 = a0, c1 = a0, c2 = a0, c3 = a0;
    float32x4_t d0 = a0, d1 = a0, d2 = a0, d3 = a0;
    int i = 0;
    for (; i + 8 <= in; i += 8) {
        const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        const float32x4_t y0 = vld1q_f32(y + i), y1 = vld1q_f32(y + i + 4);
        float32x4_t lo, hi;
        lo = vld1q_f32(w0 + i); hi = vld1q_f32(w0 + i + 4);
        a0 = vfmaq_f32(a0, lo, x0); b0 = vfmaq_f32(b0, hi, x1);
        c0 = vfmaq_f32(c0, lo, y0); d0 = vfmaq_f32(d0, hi, y1);
        lo = vld1q_f32(w1 + i); hi = vld1q_f32(w1 + i + 4);
        a1 = vfmaq_f32(a1, lo, x0); b1 = vfmaq_f32(b1, hi, x1);
        c1 = vfmaq_f32(c1, lo, y0); d1 = vfmaq_f32(d1, hi, y1);
        lo = vld1q_f32(w2 + i); hi = vld1q_f32(w2 + i + 4);
        a2 = vfmaq_f32(a2, lo, x0); b2 = vfmaq_f32(b2, hi, x1);
        c2 = vfmaq_f32(c2, lo, y0); d2 = vfmaq_f32(d2, hi, y1);
        lo = vld1q_f32(w3 + i); hi = vld1q_f32(w3 + i + 4);
        a3 = vfmaq_f32(a3, lo, x0); b3 = vfmaq_f32(b3, hi, x1);
        c3 = vfmaq_f32(c3, lo, y0); d3 = vfmaq_f32(d3, hi, y1);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0, b0)), s1 = vaddvq_f32(vaddq_f32(a1, b1));
    float s2 = vaddvq_f32(vaddq_f32(a2, b2)), s3 = vaddvq_f32(vaddq_f32(a3, b3));
    float t0 = vaddvq_f32(vaddq_f32(c0, d0)), t1 = vaddvq_f32(vaddq_f32(c1, d1));
    float t2 = vaddvq_f32(vaddq_f32(c2, d2)), t3 = vaddvq_f32(vaddq_f32(c3, d3));
    for (; i < in; i++) {
        const float xi = x[i], yi = y[i];
        s0 += w0[i] * xi; s1 += w1[i] * xi; s2 += w2[i] * xi; s3 += w3[i] * xi;
        t0 += w0[i] * yi; t1 += w1[i] * yi; t2 += w2[i] * yi; t3 += w3[i] * yi;
    }
    outx[0] = s0; outx[1] = s1; outx[2] = s2; outx[3] = s3;
    outy[0] = t0; outy[1] = t1; outy[2] = t2; outy[3] = t3;
}
#endif

/* Single-row f32 dot, for layers with fewer than four outputs. */
static float tk__dot1_f32(const float *restrict w, const float *restrict x,
                          int in) {
    float s = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (; i + 16 <= in; i += 16) {
        a = vfmaq_f32(a, vld1q_f32(w + i),      vld1q_f32(x + i));
        b = vfmaq_f32(b, vld1q_f32(w + i + 4),  vld1q_f32(x + i + 4));
        c = vfmaq_f32(c, vld1q_f32(w + i + 8),  vld1q_f32(x + i + 8));
        d = vfmaq_f32(d, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    for (; i + 4 <= in; i += 4) a = vfmaq_f32(a, vld1q_f32(w + i), vld1q_f32(x + i));
    s = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= in; i += 4) {
        s0 += w[i + 0] * x[i + 0];
        s1 += w[i + 1] * x[i + 1];
        s2 += w[i + 2] * x[i + 2];
        s3 += w[i + 3] * x[i + 3];
    }
    s = (s0 + s1) + (s2 + s3);
#endif
    for (; i < in; i++) s += w[i] * x[i];
    return s;
}

/* t + a*b with the rounding pinned: fused where the target has the instruction.
 * Left to the compiler, the vector body fused and the scalar tail did not. */
#if defined(__aarch64__)
#define TK__MADD(t, a, b) __builtin_fmaf((a), (b), (t))
#else
#define TK__MADD(t, a, b) ((t) + (a) * (b))
#endif

enum { TK_AXPY_RUN = 64 };       /* terms callers gather before applying them */

/* d[i] += sum_k g[k] * v[k][i] over m terms, four at a time. The updates are
 * chained in order, so the bits are those of m separate passes, but d is loaded
 * and stored once per four. Callers leave out terms with g = 0: a relu layer
 * zeroes about half of them, and 0 * inf would turn d into nan. */
static void axpy_terms(float *restrict d, const float *const *v, const float *g,
                       int m, int n) {
    int k = 0;
    for (; k + 4 <= m; k += 4) {
        const float *restrict a = v[k],     *restrict b = v[k + 1],
                    *restrict c = v[k + 2], *restrict e = v[k + 3];
        const float g0 = g[k], g1 = g[k + 1], g2 = g[k + 2], g3 = g[k + 3];
        for (int i = 0; i < n; i++) {
            float t = d[i];
            t = TK__MADD(t, g0, a[i]);
            t = TK__MADD(t, g1, b[i]);
            t = TK__MADD(t, g2, c[i]);
            t = TK__MADD(t, g3, e[i]);
            d[i] = t;
        }
    }
    for (; k < m; k++) {
        const float *restrict vk = v[k];
        const float gk = g[k];
        for (int i = 0; i < n; i++) d[i] = TK__MADD(d[i], gk, vk[i]);
    }
}

/* One sample's forward GEMM: Z/Y rows are out_c x npatch, 4 filter rows per
 * sweep so every patch load is shared (register blocking, see tk__dot4_f32). */
static void conv_gemm(const float *restrict K, const float *restrict cols,
                      const float *restrict bias,
                      float *restrict Zs, float *restrict Ys,
                      int out_c, int npatch, int kdim, tk_activation_t act) {
    int oc = 0;
    for (; oc + 4 <= out_c; oc += 4) {
        for (int p = 0; p < npatch; p++) {
            float s[4];
            tk__dot4_f32(K + (size_t)oc * kdim, kdim,
                         cols + (size_t)p * kdim, s);
            for (int k = 0; k < 4; k++) {
                const float z = s[k] + (bias ? bias[oc + k] : 0.0f);
                if (Zs) Zs[(size_t)(oc + k) * npatch + p] = z;
                Ys[(size_t)(oc + k) * npatch + p] = tk_act_scalar(z, act);
            }
        }
    }
    if (oc < out_c && out_c >= 4) {               /* 1..3 left, as linb_fwd_range */
        const int st = out_c - 4;
        for (int p = 0; p < npatch; p++) {
            float s[4];
            tk__dot4_f32(K + (size_t)st * kdim, kdim,
                         cols + (size_t)p * kdim, s);
            for (int k = oc - st; k < 4; k++) {
                const float z = s[k] + (bias ? bias[st + k] : 0.0f);
                if (Zs) Zs[(size_t)(st + k) * npatch + p] = z;
                Ys[(size_t)(st + k) * npatch + p] = tk_act_scalar(z, act);
            }
        }
        return;
    }
    for (; oc < out_c; oc++) {
        const float *restrict kr = K + (size_t)oc * kdim;
        float *restrict zr = Zs ? Zs + (size_t)oc * npatch : NULL;
        float *restrict yr = Ys + (size_t)oc * npatch;
        const float b = bias ? bias[oc] : 0.0f;
        for (int p = 0; p < npatch; p++) {
            const float z = b + tk__dot1_f32(kr, cols + (size_t)p * kdim, kdim);
            if (zr) zr[p] = z;
            yr[p] = tk_act_scalar(z, act);
        }
    }
}

/* Scratch-free fallback (and the reference the tests cross-check): direct
 * bounds-checked loops over samples [s0, s1). */
static void conv_fwd_direct(const float *restrict X, const float *restrict K,
                            const float *restrict bias,
                            float *restrict Z, float *restrict Y,
                            int s0, int s1, int in_c, int in_h, int in_w,
                            int out_c, int kh, int kw, int stride, int pad,
                            int oh, int ow, tk_activation_t act) {
    const size_t in_sz = (size_t)in_c * in_h * in_w;
    const size_t out_sz = (size_t)out_c * oh * ow;
    for (int s = s0; s < s1; s++) {
        const float *restrict xs = X + (size_t)s * in_sz;
        for (int oc = 0; oc < out_c; oc++) {
            const float *restrict kf = K + (size_t)oc * in_c * kh * kw;
            for (int oy = 0; oy < oh; oy++) {
                for (int ox = 0; ox < ow; ox++) {
                    float z = bias ? bias[oc] : 0.0f;
                    const int iy0 = oy * stride - pad, ix0 = ox * stride - pad;
                    for (int c = 0; c < in_c; c++)
                        for (int ky = 0; ky < kh; ky++) {
                            const int iy = iy0 + ky;
                            if (iy < 0 || iy >= in_h) continue;
                            for (int kx = 0; kx < kw; kx++) {
                                const int ix = ix0 + kx;
                                if (ix < 0 || ix >= in_w) continue;
                                z += kf[((size_t)c * kh + ky) * kw + kx]
                                   * xs[((size_t)c * in_h + iy) * in_w + ix];
                            }
                        }
                    const size_t o = (size_t)s * out_sz
                                   + ((size_t)oc * oh + oy) * ow + ox;
                    if (Z) Z[o] = z;
                    Y[o] = tk_act_scalar(z, act);
                }
            }
        }
    }
}

/* --- batched conv GEMM (large shapes) --------------------------------------
 *
 * The per-sample path above re-streams K (out_c x kdim) from L2 for every
 * sample and re-reads the sample's im2col scratch once per 4-row filter
 * block. For large shapes the whole batch is instead ONE GEMM,
 *   C (out_c x n*oh*ow) = A (K, out_c x kdim) . B (im2col, kdim x n*oh*ow),
 * blocked BLIS-style (Van Zee & van de Geijn, 2015, "BLIS: A Framework for
 * Rapidly Instantiating BLAS Functionality"): A is packed once per call into
 * MR-row micro-panels, B is packed one NR-column micro-panel at a time (NC
 * columns is the threading/panel granularity, and a panel spans batch
 * samples), and an MR x NR register tile of C accumulates over the full kdim.
 * The full-batch im2col matrix is never materialized (rejected in RELEASES
 * v0.2.1: n x the footprint); the per-worker footprint is one kdim x NR
 * micro-panel, because the kernel finishes with one before the next is
 * packed -- buffering the whole NC panel cost NC/NR times that for nothing.
 *
 * kdim is NOT blocked: target shapes keep it small (<= 576 for a 64-channel
 * 3x3 layer), so one A micro-panel (MR*kdim) plus one B micro-panel
 * (kdim*NR) sit comfortably in the M4's 128 KB L1d and the register tile
 * accumulates the whole dot in one pass -- no partial-C traffic, and bias +
 * activation fold into the tile store. Threading is over column panels;
 * every output element is accumulated in the same k-order by the same
 * kernel, so the forward is bit-identical across thread counts. */

#if defined(__aarch64__)
  /* 6x16 f32 tile: 24 accumulator registers + 1 A + 4 B of the 32 NEON
   * registers. An 8x12 tile (same 24 accumulators) measured ~8% slower once
   * packing became run-based: NR=16 needs fewer micro-panels (less pack
   * bookkeeping, and 16 | 32 = the common ow, so runs stay whole) and
   * streams less A per FLOP. See DESIGN.md, rejected list;
   * TK_CONV_TILE_8X12 keeps the loser buildable for re-measurement. */
  #if defined(TK_CONV_TILE_8X12)
enum { TK_CONV_MR = 8, TK_CONV_NR = 12 };
  #else
enum { TK_CONV_MR = 6, TK_CONV_NR = 16 };
  #endif
#elif defined(__x86_64__)
/* 6x16: 12 YMM accumulators + 2 B + 1 A broadcast of the 16 YMM registers. */
enum { TK_CONV_MR = 6, TK_CONV_NR = 16 };
#else
enum { TK_CONV_MR = 4, TK_CONV_NR = 4 };
#endif

/* B micro-panels packed per burst. The kernel consumes a micro-panel
 * completely before the next is needed, so this -- not a whole panel --
 * is what the packed-B scratch has to hold: PB*NR*kdim floats per worker. It is
 * also the unit columns are handed to threads in. PB>1 keeps the X read one
 * long stream, which short-kdim shapes (the 3-channel VGG stem, kdim=27) are
 * bound by. */
#ifndef TK_CONV_PB
#define TK_CONV_PB 4
#endif

/* Outputs with fewer patches than this per sample take the per-sample path: a
 * tile is TK_CONV_NR patches wide, so a 1x1 output would fill one in sixteen
 * lanes of packed data. Everything larger is faster as a batch GEMM. */
#define TK_CONV_GEMM_MIN_PATCH 16

typedef struct {
    int n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, oh, ow;
    int npatch, kdim;
    size_t in_sz, out_sz;        /* per-sample X / Y sizes */
    long ncols;                  /* n * npatch, the GEMM N dimension */
} tk_conv_geom;

static tk_conv_geom conv_geom(int n, int in_c, int in_h, int in_w, int out_c,
                              int kh, int kw, int stride, int pad,
                              int oh, int ow) {
    tk_conv_geom g;
    g.n = n; g.in_c = in_c; g.in_h = in_h; g.in_w = in_w; g.out_c = out_c;
    g.kh = kh; g.kw = kw; g.stride = stride; g.pad = pad; g.oh = oh; g.ow = ow;
    g.npatch = oh * ow; g.kdim = in_c * kh * kw;
    g.in_sz = (size_t)in_c * in_h * in_w;
    g.out_sz = (size_t)out_c * g.npatch;
    g.ncols = (long)n * g.npatch;
    return g;
}

/* Pack the filter matrix into MR-row micro-panels: Ap[panel][k][MR],
 * k-major so the kernel loads MR contiguous A values per k step; rows past
 * out_c are zero-filled so edge tiles run the same kernel. */
static void convg_pack_A(const float *restrict K, float *restrict Ap,
                         int out_c, int kdim) {
    const int MR = TK_CONV_MR;
    for (int oc0 = 0; oc0 < out_c; oc0 += MR) {
        const int m = (out_c - oc0 < MR) ? out_c - oc0 : MR;
        float *restrict dst = Ap + (size_t)(oc0 / MR) * kdim * MR;
        for (int k = 0; k < kdim; k++)
            for (int i = 0; i < MR; i++)
                *dst++ = (i < m) ? K[(size_t)(oc0 + i) * kdim + k] : 0.0f;
    }
}

/* Pack `run` consecutive-ox columns (one sample, one output row) into a
 * micro-panel at column offset `dst`: dst[k*NR + t], k walks (c, ky, kx),
 * out-of-image taps zero-filled. At stride 1 the t loop is a contiguous
 * clipped copy from one X row -- the packing cost is a straight stream, not
 * a per-element bounds check (measured 1.5x on the whole forward). */
static void convg_pack_run(const float *restrict xs, float *restrict dst,
                           int run, int oy, int ox, const tk_conv_geom *g) {
    const int NR = TK_CONV_NR;
    const int iy0 = oy * g->stride - g->pad, ixb = ox * g->stride - g->pad;
    float *restrict d = dst;
    for (int c = 0; c < g->in_c; c++) {
        const float *restrict plane = xs + (size_t)c * g->in_h * g->in_w;
        for (int ky = 0; ky < g->kh; ky++) {
            const int iy = iy0 + ky;
            if (iy < 0 || iy >= g->in_h) {
                for (int kx = 0; kx < g->kw; kx++, d += NR)
                    for (int t = 0; t < run; t++) d[t] = 0.0f;
                continue;
            }
            const float *restrict row = plane + (size_t)iy * g->in_w;
            if (g->stride == 1) {
                for (int kx = 0; kx < g->kw; kx++, d += NR) {
                    const int lo = ixb + kx;         /* src ix for t = 0 */
                    int a = lo < 0 ? -lo : 0;        /* first in-image t */
                    if (a > run) a = run;        /* the run ends left of the image */
                    int b = (lo + run > g->in_w) ? g->in_w - lo : run;
                    if (b < a) b = a;
                    for (int t = 0; t < a; t++)   d[t] = 0.0f;
                    for (int t = a; t < b; t++)   d[t] = row[lo + t];
                    for (int t = b; t < run; t++) d[t] = 0.0f;
                }
            } else {
                for (int kx = 0; kx < g->kw; kx++, d += NR)
                    for (int t = 0; t < run; t++) {
                        const int ix = ixb + t * g->stride + kx;
                        d[t] = (ix >= 0 && ix < g->in_w) ? row[ix] : 0.0f;
                    }
            }
        }
    }
}

/* Pack im2col columns [j0, j0+jn), jn <= NR, into ONE NR-column micro-panel
 * Bp[k][NR]. Column j is output pixel (sample j/npatch, patch j%npatch); the
 * panel's columns are split into runs sharing (sample, output row) so
 * convg_pack_run can stream them. Columns past jn are zero-filled (the kernel
 * always runs full NR).
 *
 * A burst of up to TK_CONV_PB micro-panels per call, not a whole NC panel:
 * the kernel consumes a micro-panel completely (sweeping every A panel against
 * it) before the next is needed, so buffering all NC/NR of them widens the
 * per-worker footprint by NC/(PB*NR) -- 590 KB instead of 147 KB at the VGG
 * 64-channel shape -- for nothing. NC stays the threading granularity. */
static void convg_pack_B(const float *restrict X, float *restrict Bp,
                         const tk_conv_geom *g, long j0, int nb) {
    const int NR = TK_CONV_NR;
    for (int jj = 0; jj < nb; jj += NR) {
        const int jn = (nb - jj < NR) ? nb - jj : NR;
        float *restrict dst = Bp + (size_t)(jj / NR) * g->kdim * NR;
        if (jn < NR)                                  /* pad columns to NR */
            memset(dst, 0, (size_t)g->kdim * NR * sizeof(float));
        int t = 0;
        while (t < jn) {
            const long j = j0 + jj + t;
            const int s = (int)(j / g->npatch), p = (int)(j % g->npatch);
            const int oy = p / g->ow, ox = p % g->ow;
            int run = g->ow - ox;                     /* to end of output row */
            if (run > jn - t) run = jn - t;
            convg_pack_run(X + (size_t)s * g->in_sz, dst + t, run, oy, ox, g);
            t += run;
        }
    }
}

/* MR x NR micro-kernel over packed panels: Ct[MR][NR] = sum_k A[k][:] outer
 * B[k][:]. Portable C form; each accumulator is one register, fully
 * unrolled by the compiler (the local array never escapes). Fallback for
 * targets without an explicit kernel below. */
#if !defined(__aarch64__)
static void convg_kern_c(int kc, const float *restrict A,
                         const float *restrict B, float *restrict Ct) {
    float acc[TK_CONV_MR * TK_CONV_NR] = { 0 };
    for (int k = 0; k < kc; k++) {
        const float *restrict a = A + (size_t)k * TK_CONV_MR;
        const float *restrict b = B + (size_t)k * TK_CONV_NR;
        for (int i = 0; i < TK_CONV_MR; i++)
            for (int j = 0; j < TK_CONV_NR; j++)
                acc[i * TK_CONV_NR + j] += a[i] * b[j];
    }
    memcpy(Ct, acc, sizeof acc);
}
#endif /* !__aarch64__ */

#if defined(__aarch64__) && defined(TK_CONV_TILE_8X12)
/* NEON 8x12 outer-product kernel. Per k step: 2 A loads + 3 B loads feed 24
 * independent FMAs (one per accumulator), so unlike the dot-product kernels
 * there is no per-accumulator latency chain to split -- each accumulator
 * sees one FMA every ~6 cycles against ~4-cycle FMA latency (the same
 * latency-vs-throughput argument as ops.c's dual chains, satisfied here by
 * tile width instead). vfmaq_laneq broadcasts A lanes for free. */
static void convg_kern_neon(int kc, const float *restrict A,
                            const float *restrict B, float *restrict Ct) {
    float32x4_t c00 = vdupq_n_f32(0), c01 = c00, c02 = c00;
    float32x4_t c10 = c00, c11 = c00, c12 = c00;
    float32x4_t c20 = c00, c21 = c00, c22 = c00;
    float32x4_t c30 = c00, c31 = c00, c32 = c00;
    float32x4_t c40 = c00, c41 = c00, c42 = c00;
    float32x4_t c50 = c00, c51 = c00, c52 = c00;
    float32x4_t c60 = c00, c61 = c00, c62 = c00;
    float32x4_t c70 = c00, c71 = c00, c72 = c00;
    /* k unrolled x2: halves the loop overhead per 24-FMA block and lets the
     * scheduler overlap the next step's loads with this step's FMAs. Each
     * accumulator still sees strictly sequential k order (same numerics). */
#define TK__CONV_STEP(o)                                                      \
    do {                                                                      \
        const float32x4_t b0 = vld1q_f32(B + 12 * (o)),                       \
                          b1 = vld1q_f32(B + 12 * (o) + 4),                   \
                          b2 = vld1q_f32(B + 12 * (o) + 8);                   \
        const float32x4_t a0 = vld1q_f32(A + 8 * (o)),                        \
                          a1 = vld1q_f32(A + 8 * (o) + 4);                    \
        c00 = vfmaq_laneq_f32(c00, b0, a0, 0);                                \
        c01 = vfmaq_laneq_f32(c01, b1, a0, 0);                                \
        c02 = vfmaq_laneq_f32(c02, b2, a0, 0);                                \
        c10 = vfmaq_laneq_f32(c10, b0, a0, 1);                                \
        c11 = vfmaq_laneq_f32(c11, b1, a0, 1);                                \
        c12 = vfmaq_laneq_f32(c12, b2, a0, 1);                                \
        c20 = vfmaq_laneq_f32(c20, b0, a0, 2);                                \
        c21 = vfmaq_laneq_f32(c21, b1, a0, 2);                                \
        c22 = vfmaq_laneq_f32(c22, b2, a0, 2);                                \
        c30 = vfmaq_laneq_f32(c30, b0, a0, 3);                                \
        c31 = vfmaq_laneq_f32(c31, b1, a0, 3);                                \
        c32 = vfmaq_laneq_f32(c32, b2, a0, 3);                                \
        c40 = vfmaq_laneq_f32(c40, b0, a1, 0);                                \
        c41 = vfmaq_laneq_f32(c41, b1, a1, 0);                                \
        c42 = vfmaq_laneq_f32(c42, b2, a1, 0);                                \
        c50 = vfmaq_laneq_f32(c50, b0, a1, 1);                                \
        c51 = vfmaq_laneq_f32(c51, b1, a1, 1);                                \
        c52 = vfmaq_laneq_f32(c52, b2, a1, 1);                                \
        c60 = vfmaq_laneq_f32(c60, b0, a1, 2);                                \
        c61 = vfmaq_laneq_f32(c61, b1, a1, 2);                                \
        c62 = vfmaq_laneq_f32(c62, b2, a1, 2);                                \
        c70 = vfmaq_laneq_f32(c70, b0, a1, 3);                                \
        c71 = vfmaq_laneq_f32(c71, b1, a1, 3);                                \
        c72 = vfmaq_laneq_f32(c72, b2, a1, 3);                                \
    } while (0)
    int k = 0;
    for (; k + 2 <= kc; k += 2) {
        TK__CONV_STEP(0);
        TK__CONV_STEP(1);
        A += 16; B += 24;
    }
    if (k < kc) TK__CONV_STEP(0);
#undef TK__CONV_STEP
    vst1q_f32(Ct,      c00); vst1q_f32(Ct +  4, c01); vst1q_f32(Ct +  8, c02);
    vst1q_f32(Ct + 12, c10); vst1q_f32(Ct + 16, c11); vst1q_f32(Ct + 20, c12);
    vst1q_f32(Ct + 24, c20); vst1q_f32(Ct + 28, c21); vst1q_f32(Ct + 32, c22);
    vst1q_f32(Ct + 36, c30); vst1q_f32(Ct + 40, c31); vst1q_f32(Ct + 44, c32);
    vst1q_f32(Ct + 48, c40); vst1q_f32(Ct + 52, c41); vst1q_f32(Ct + 56, c42);
    vst1q_f32(Ct + 60, c50); vst1q_f32(Ct + 64, c51); vst1q_f32(Ct + 68, c52);
    vst1q_f32(Ct + 72, c60); vst1q_f32(Ct + 76, c61); vst1q_f32(Ct + 80, c62);
    vst1q_f32(Ct + 84, c70); vst1q_f32(Ct + 88, c71); vst1q_f32(Ct + 92, c72);
}

#elif defined(__aarch64__)
/* NEON 6x16 kernel (the default tile): 24 accumulators, 4 B loads + 1.5 A
 * loads per k step feed 24 independent FMAs -- one FMA per accumulator per
 * k step against ~4-cycle FMA latency, covered by tile width (the ops.c
 * dual-chain argument, satisfied structurally). */
static void convg_kern_neon(int kc, const float *restrict A,
                            const float *restrict B, float *restrict Ct) {
    float32x4_t c0[4], c1[4], c2[4], c3[4], c4[4], c5[4];
    for (int j = 0; j < 4; j++)
        c0[j] = c1[j] = c2[j] = c3[j] = c4[j] = c5[j] = vdupq_n_f32(0);
    for (int k = 0; k < kc; k++) {
        const float32x4_t a0 = vld1q_f32(A);       /* rows 0-3 */
        const float32x2_t a1 = vld1_f32(A + 4);    /* rows 4-5 */
        for (int j = 0; j < 4; j++) {
            const float32x4_t b = vld1q_f32(B + 4 * j);
            c0[j] = vfmaq_laneq_f32(c0[j], b, a0, 0);
            c1[j] = vfmaq_laneq_f32(c1[j], b, a0, 1);
            c2[j] = vfmaq_laneq_f32(c2[j], b, a0, 2);
            c3[j] = vfmaq_laneq_f32(c3[j], b, a0, 3);
            c4[j] = vfmaq_lane_f32(c4[j], b, a1, 0);
            c5[j] = vfmaq_lane_f32(c5[j], b, a1, 1);
        }
        A += 6; B += 16;
    }
    for (int j = 0; j < 4; j++) {
        vst1q_f32(Ct +      4 * j, c0[j]); vst1q_f32(Ct + 16 + 4 * j, c1[j]);
        vst1q_f32(Ct + 32 + 4 * j, c2[j]); vst1q_f32(Ct + 48 + 4 * j, c3[j]);
        vst1q_f32(Ct + 64 + 4 * j, c4[j]); vst1q_f32(Ct + 80 + 4 * j, c5[j]);
    }
}

#elif defined(__x86_64__)
#include <immintrin.h>
#define TK_CONV_HAVE_AVX2 1

/* Same cached runtime check as ops.c (private there; conv must not touch
 * ops.c): compile the AVX2 kernel unconditionally via the target attribute,
 * call it only when the CPU reports AVX2+FMA. */
static int tk__conv_cpu_avx2(void) {
    static int cached = -1;
    if (cached < 0) cached = (__builtin_cpu_supports("avx2")
                              && __builtin_cpu_supports("fma"));
    return cached;
}

/* AVX2 6x16 outer-product kernel: 12 YMM accumulators, 2 B loads + 6 A
 * broadcasts per k step feed 12 independent FMAs across ports 0/1 -- tile
 * width covers the FMA latency-throughput product exactly as the NEON
 * kernel does (and as ops.c's 8-chain dot kernel argues). */
__attribute__((target("avx2,fma")))
static void convg_kern_avx2(int kc, const float *restrict A,
                            const float *restrict B, float *restrict Ct) {
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00,
           c20 = c00, c21 = c00, c30 = c00, c31 = c00,
           c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    for (int k = 0; k < kc; k++) {
        const __m256 b0 = _mm256_loadu_ps(B), b1 = _mm256_loadu_ps(B + 8);
        __m256 a;
        a = _mm256_broadcast_ss(A + 0);
        c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        A += 6; B += 16;
    }
    _mm256_storeu_ps(Ct,      c00); _mm256_storeu_ps(Ct +  8, c01);
    _mm256_storeu_ps(Ct + 16, c10); _mm256_storeu_ps(Ct + 24, c11);
    _mm256_storeu_ps(Ct + 32, c20); _mm256_storeu_ps(Ct + 40, c21);
    _mm256_storeu_ps(Ct + 48, c30); _mm256_storeu_ps(Ct + 56, c31);
    _mm256_storeu_ps(Ct + 64, c40); _mm256_storeu_ps(Ct + 72, c41);
    _mm256_storeu_ps(Ct + 80, c50); _mm256_storeu_ps(Ct + 88, c51);
}
#endif /* arch kernels */

static inline void convg_kern(int kc, const float *restrict A,
                              const float *restrict B, float *restrict Ct) {
#if defined(__aarch64__)
    convg_kern_neon(kc, A, B, Ct);        /* NEON is arm64 baseline */
#else
  #if defined(TK_CONV_HAVE_AVX2)
    if (tk__conv_cpu_avx2()) { convg_kern_avx2(kc, A, B, Ct); return; }
  #endif
    convg_kern_c(kc, A, B, Ct);
#endif
}

/* Store an m x nf tile of C into Z/Y with bias + activation. Y rows are
 * contiguous per sample (stride npatch between filter rows); a tile whose
 * columns cross a sample boundary is split at the boundary. The Z test and
 * the activation dispatch are hoisted OUT of the element loops: a
 * per-element switch (or NULL test) de-vectorizes the store, which measured
 * ~6 ms of a 16 ms forward -- the same lesson as tk_activate's switch
 * benchmark, applied to a two-destination loop. relu/identity get branchless
 * vectorizable bodies; other activations take the scalar switch. */
static void convg_store(const float *restrict Ct, float *Z, float *Y,
                        const float *bias, const tk_conv_geom *g,
                        tk_activation_t act, int oc0, int m,
                        long j0, int nf) {
    int done = 0;
    while (done < nf) {
        const long j = j0 + done;
        const int s = (int)(j / g->npatch), p = (int)(j % g->npatch);
        int chunk = g->npatch - p;
        if (chunk > nf - done) chunk = nf - done;
        const size_t base = (size_t)s * g->out_sz + p;
        for (int i = 0; i < m; i++) {
            const float b = bias ? bias[oc0 + i] : 0.0f;
            const float *restrict src = Ct + (size_t)i * TK_CONV_NR + done;
            float *restrict yr = Y + base + (size_t)(oc0 + i) * g->npatch;
            if (Z) {
                float *restrict zr = Z + base + (size_t)(oc0 + i) * g->npatch;
                switch (act) {
                case TK_ACT_RELU:
                    for (int t = 0; t < chunk; t++) {
                        const float z = src[t] + b;
                        zr[t] = z; yr[t] = tk__relu(z);
                    }
                    break;
                case TK_ACT_IDENTITY:
                    for (int t = 0; t < chunk; t++) {
                        const float z = src[t] + b;
                        zr[t] = z; yr[t] = z;
                    }
                    break;
                default:
                    for (int t = 0; t < chunk; t++) {
                        const float z = src[t] + b;
                        zr[t] = z; yr[t] = tk_act_scalar(z, act);
                    }
                }
            } else {
                switch (act) {
                case TK_ACT_RELU:
                    for (int t = 0; t < chunk; t++)
                        yr[t] = tk__relu(src[t] + b);
                    break;
                case TK_ACT_IDENTITY:
                    for (int t = 0; t < chunk; t++) yr[t] = src[t] + b;
                    break;
                default:
                    for (int t = 0; t < chunk; t++)
                        yr[t] = tk_act_scalar(src[t] + b, act);
                }
            }
        }
        done += chunk;
    }
}

/* Per-worker packed-B slice size: one pack burst (see convg_pack_B). */
static size_t conv_bp_stride(int kdim) {
    return (size_t)TK_CONV_PB * TK_CONV_NR * kdim;
}

typedef struct {
    const float *X, *bias, *Ap;
    float *Z, *Y, *Bp;           /* Bp: one conv_bp_stride slice per worker */
    tk_conv_geom g;
    tk_activation_t act;
} tk_convg_fwd_ctx;

/* Columns [j0, j1): per NR-column micro-panel, pack it and sweep all filter
 * micro-panels against it (the B micro-panel stays L1-hot). */
static void convg_fwd_worker(void *pv, int j0, int j1, int worker) {
    const tk_convg_fwd_ctx *c = (const tk_convg_fwd_ctx *)pv;
    const tk_conv_geom *g = &c->g;
    const int MR = TK_CONV_MR, NR = TK_CONV_NR;
    float *Bp = c->Bp + (size_t)worker * conv_bp_stride(g->kdim);
    for (int jb = j0; jb < j1; jb += NR * TK_CONV_PB) {
        const int nb = (j1 - jb < NR * TK_CONV_PB) ? j1 - jb : NR * TK_CONV_PB;
        convg_pack_B(c->X, Bp, g, jb, nb);
        for (int jr = 0; jr < nb; jr += NR) {
            const int nf = (nb - jr < NR) ? nb - jr : NR;
            const float *restrict Bmp = Bp + (size_t)(jr / NR) * g->kdim * NR;
            for (int oc0 = 0; oc0 < g->out_c; oc0 += MR) {
                const int m = (g->out_c - oc0 < MR) ? g->out_c - oc0 : MR;
                float Ct[TK_CONV_MR * TK_CONV_NR];
                convg_kern(g->kdim, c->Ap + (size_t)(oc0 / MR) * g->kdim * MR,
                           Bmp, Ct);
                convg_store(Ct, c->Z, c->Y, c->bias, g, c->act,
                            oc0, m, jb + jr, nf);
            }
        }
    }
}

/* Whole-batch GEMM forward. Returns 0 if scratch allocation failed (caller
 * falls back to the per-sample path). */
static int conv_fwd_gemm(const float *X, const float *K, const float *bias,
                         float *Z, float *Y, const tk_conv_geom *g,
                         tk_activation_t act, int T) {
    const int mpanels = (g->out_c + TK_CONV_MR - 1) / TK_CONV_MR;
    float *Ap = malloc((size_t)mpanels * TK_CONV_MR * g->kdim * sizeof(float));
    float *Bp = malloc((size_t)T * conv_bp_stride(g->kdim) * sizeof(float));
    if (!Ap || !Bp) { free(Ap); free(Bp); return 0; }
    convg_pack_A(K, Ap, g->out_c, g->kdim);

    tk_convg_fwd_ctx c = { X, bias, Ap, Z, Y, Bp, *g, act };
    if (T > 1) tk_parallel_for_shared((int)g->ncols, TK_CONV_NR * TK_CONV_PB, T,
                                      convg_fwd_worker, &c);
    else       convg_fwd_worker(&c, 0, (int)g->ncols, 0);
    free(Ap); free(Bp);
    return 1;
}

/* --- batched conv GEMM backward --------------------------------------------
 *
 * Both gradients are GEMMs over the same packed layouts as the forward:
 *   dK (out_c x kdim)   = dZ (out_c x N) . im2col^T (N x kdim)
 *   dcols (kdim x N)    = K^T (kdim x out_c) . dZ (out_c x N),  col2im -> dX
 * with N = n*oh*ow and dZ = dY * act'(Z) computed once into scratch (the
 * only full-size intermediate; it is the same size as dY).
 *
 * Race-freedom keeps the v0.2.1 design, mapped onto the new axes:
 *   - dK reduces over N, so N is split into fixed-size column chunks and
 *     each worker accumulates a private dK partial, reduced after the join
 *     (the tk_linear_backward pattern). Chunk boundaries depend only on the
 *     thread count, so dK stays bit-reproducible at fixed MANTISSA_THREADS.
 *   - dX is split by SAMPLE (each worker owns whole samples): overlapping
 *     patches of one sample scatter into the same dX pixels, so patch-level
 *     splitting would race. The per-tile col2im scatter runs right after
 *     the micro-kernel while the tile is L1-hot; no kdim x N dcols matrix
 *     is ever materialized.
 *   - db falls out of the dZ pass with per-worker partials. */

typedef struct {
    const float *Z, *dY;
    float *dZ, *dbp;             /* dbp: one zeroed out_c slice per worker */
    tk_conv_geom g;
    tk_activation_t act;
} tk_convb_dz_ctx;

/* dZ = dY * act'(Z) for samples [s0, s1), plus db row sums. The activation
 * switch is hoisted (same de-vectorization lesson as convg_store). */
static void convb_dz_worker(void *pv, int s0, int s1, int worker) {
    const tk_convb_dz_ctx *c = (const tk_convb_dz_ctx *)pv;
    const tk_conv_geom *g = &c->g;
    float *dbp = c->dbp ? c->dbp + (size_t)worker * g->out_c : NULL;
    for (int s = s0; s < s1; s++)
        for (int oc = 0; oc < g->out_c; oc++) {
            const size_t r = (size_t)s * g->out_sz + (size_t)oc * g->npatch;
            const float *restrict zr = c->Z + r, *restrict dyr = c->dY + r;
            float *restrict dzr = c->dZ + r;
            float bsum = 0.0f;
            switch (c->act) {
            case TK_ACT_RELU:
                for (int p = 0; p < g->npatch; p++) {
                    const float v = zr[p] <= 0.0f ? 0.0f : dyr[p];
                    dzr[p] = v; bsum += v;
                }
                break;
            case TK_ACT_IDENTITY:
                for (int p = 0; p < g->npatch; p++) {
                    dzr[p] = dyr[p]; bsum += dyr[p];
                }
                break;
            default:
                for (int p = 0; p < g->npatch; p++) {
                    const float v = dyr[p] * tk_act_grad_scalar(zr[p], c->act);
                    dzr[p] = v; bsum += v;
                }
            }
            if (dbp) dbp[oc] += bsum;
        }
}

/* Reduction-dimension chunk for the dK GEMM (columns of dZ / rows of
 * im2col^T per packed block). Swept 128/256/512 on M4 (DESIGN.md). */
#ifndef TK_CONV_JC
#define TK_CONV_JC 256
#endif

/* Taps per thread from which dK is split by taps instead of by columns. */
#ifndef TK_CONV_TAP_SPLIT
#define TK_CONV_TAP_SPLIT 96
#endif

/* Pack dZ columns [j0, j0+jc) as the dK GEMM's A: Ap[mpanel][k][MR], where
 * k walks the chunk's columns and lanes are MR consecutive out_c rows
 * (zero-padded). Consecutive k = consecutive patches of one sample, so the
 * MR strided source rows stay in cache across the k loop. */
static void convb_pack_dzT(const float *restrict dZ, float *restrict Ap,
                           const tk_conv_geom *g, long j0, int jc) {
    const int MR = TK_CONV_MR;
    for (int oc0 = 0; oc0 < g->out_c; oc0 += MR) {
        const int m = (g->out_c - oc0 < MR) ? g->out_c - oc0 : MR;
        float *restrict dst = Ap + (size_t)(oc0 / MR) * jc * MR;
        for (int k = 0; k < jc; k++) {
            const long j = j0 + k;
            const int s = (int)(j / g->npatch), p = (int)(j % g->npatch);
            const float *restrict base =
                dZ + (size_t)s * g->out_sz + (size_t)oc0 * g->npatch + p;
            for (int i = 0; i < m; i++)
                dst[i] = base[(size_t)i * g->npatch];
            for (int i = m; i < MR; i++) dst[i] = 0.0f;
            dst += MR;
        }
    }
}

/* Pack im2col rows [j0, j0+jc) for ONE NR-tap micro-panel of the dK GEMM's B:
 * Bp[k][NR], lanes = kdim taps [kd0, kd0+NR). Loops tap-outer / column-inner
 * in runs sharing (sample, output row), so at stride 1 each tap reads a
 * contiguous X row segment; the NR-strided writes land one cache line apart
 * and each line is filled across the r loop.
 *
 * A burst of up to TK_CONV_PB tap panels per call for the same reason as
 * convg_pack_B: the kd0 loop in convb_dk_worker finishes with a panel before
 * asking for the next, so buffering all kdim/NR of them costs
 * kdim/(PB*NR) x the per-worker footprint (590 KB instead of 64 KB at the VGG
 * 64-channel shape). */
static void convb_pack_colsT(const float *restrict X, float *restrict Bp,
                             const tk_conv_geom *g, long j0, int jc,
                             int kd0, int ntap) {
    const int NR = TK_CONV_NR;
    const int khw = g->kh * g->kw;
    for (int kk = 0; kk < ntap; kk += NR) {
    const int nt = (ntap - kk < NR) ? ntap - kk : NR;
    float *restrict pan = Bp + (size_t)(kk / NR) * jc * NR;
    int k = 0;
    while (k < jc) {
        const long j = j0 + k;
        const int s = (int)(j / g->npatch), p = (int)(j % g->npatch);
        const int oy = p / g->ow, ox = p % g->ow;
        int run = g->ow - ox;
        if (run > jc - k) run = jc - k;
        const float *restrict xs = X + (size_t)s * g->in_sz;
        const int iy0 = oy * g->stride - g->pad;
        const int ixb = ox * g->stride - g->pad;
        for (int t = 0; t < NR; t++) {
            float *restrict d = pan + (size_t)k * NR + t;
            if (t >= nt) {
                for (int r = 0; r < run; r++) d[(size_t)r * NR] = 0.0f;
                continue;
            }
            const int kd = kd0 + kk + t;
            const int c = kd / khw, rem = kd % khw;
            const int ky = rem / g->kw, kx = rem % g->kw;
            const int iy = iy0 + ky;
            if (iy < 0 || iy >= g->in_h) {
                for (int r = 0; r < run; r++) d[(size_t)r * NR] = 0.0f;
                continue;
            }
            const float *restrict row =
                xs + ((size_t)c * g->in_h + iy) * g->in_w;
            if (g->stride == 1) {
                const int lo = ixb + kx;
                int a = lo < 0 ? -lo : 0;
                if (a > run) a = run;        /* the run ends left of the image */
                int b = (lo + run > g->in_w) ? g->in_w - lo : run;
                if (b < a) b = a;
                for (int r = 0; r < a; r++)   d[(size_t)r * NR] = 0.0f;
                for (int r = a; r < b; r++)   d[(size_t)r * NR] = row[lo + r];
                for (int r = b; r < run; r++) d[(size_t)r * NR] = 0.0f;
            } else {
                for (int r = 0; r < run; r++) {
                    const int ix = ixb + r * g->stride + kx;
                    d[(size_t)r * NR] =
                        (ix >= 0 && ix < g->in_w) ? row[ix] : 0.0f;
                }
            }
        }
        k += run;
    }
    }
}

typedef struct {
    const float *X, *dZ;
    float *dK, *part;            /* worker 0 adds into dK, worker w > 0 into
                                  * slice w-1 of part (columns split only) */
    float *Ap, *Bp;              /* per-worker pack scratch */
    tk_conv_geom g;
    int jc, nchunks;             /* columns per chunk, <= TK_CONV_JC */
    int mpad;                    /* out_c rounded up to MR */
} tk_convb_dk_ctx;

/* Accumulate chunk `ch`'s share of dK for taps [k0, k1), k0 on the NR grid. */
static void convb_dk_chunk(const tk_convb_dk_ctx *c, int ch, int k0, int k1,
                           float *restrict Ap, float *restrict Bp,
                           float *restrict dKp) {
    const tk_conv_geom *g = &c->g;
    const int MR = TK_CONV_MR, NR = TK_CONV_NR;
    const long j0 = (long)ch * c->jc;
    const int jc = (g->ncols - j0 < c->jc) ? (int)(g->ncols - j0) : c->jc;
    convb_pack_dzT(c->dZ, Ap, g, j0, jc);
    for (int kb = k0; kb < k1; kb += NR * TK_CONV_PB) {
        const int nt = (k1 - kb < NR * TK_CONV_PB) ? k1 - kb : NR * TK_CONV_PB;
        convb_pack_colsT(c->X, Bp, g, j0, jc, kb, nt);
        for (int kd0 = 0; kd0 < nt; kd0 += NR) {
            const int nf = (nt - kd0 < NR) ? nt - kd0 : NR;
            const float *restrict Bmp = Bp + (size_t)(kd0 / NR) * jc * NR;
            for (int oc0 = 0; oc0 < g->out_c; oc0 += MR) {
                const int m = (g->out_c - oc0 < MR) ? g->out_c - oc0 : MR;
                float Ct[TK_CONV_MR * TK_CONV_NR];
                convg_kern(jc, Ap + (size_t)(oc0 / MR) * jc * MR, Bmp, Ct);
                for (int i = 0; i < m; i++) {
                    float *restrict dkr =
                        dKp + (size_t)(oc0 + i) * g->kdim + kb + kd0;
                    const float *restrict src = Ct + (size_t)i * NR;
                    for (int t = 0; t < nf; t++) dkr[t] += src[t];
                }
            }
        }
    }
}

/* Split by columns: chunks [c0, c1) into this worker's own dK partial. */
static void convb_dk_worker(void *pv, int c0, int c1, int worker) {
    const tk_convb_dk_ctx *c = (const tk_convb_dk_ctx *)pv;
    float *Ap = c->Ap + (size_t)worker * c->mpad * TK_CONV_JC;
    float *Bp = c->Bp + (size_t)worker * TK_CONV_PB * TK_CONV_NR * TK_CONV_JC;
    float *dKp = worker == 0 ? c->dK
               : c->part + (size_t)(worker - 1) * c->g.out_c * c->g.kdim;
    for (int ch = c0; ch < c1; ch++)
        convb_dk_chunk(c, ch, 0, c->g.kdim, Ap, Bp, dKp);
}

/* Split by taps: every chunk, but only dK columns [k0, k1), written in place.
 * Each worker packs dZ for itself, a T/kdim share of the pass, and in return
 * there is no per-worker dK to allocate and sum. */
static void convb_dk_tap_worker(void *pv, int k0, int k1, int worker) {
    const tk_convb_dk_ctx *c = (const tk_convb_dk_ctx *)pv;
    float *Ap = c->Ap + (size_t)worker * c->mpad * TK_CONV_JC;
    float *Bp = c->Bp + (size_t)worker * TK_CONV_PB * TK_CONV_NR * TK_CONV_JC;
    for (int ch = 0; ch < c->nchunks; ch++)
        convb_dk_chunk(c, ch, k0, k1, Ap, Bp, c->dK);
}

/* Pack K^T as the dX GEMM's A: Kt[mpanel][k=oc][MR], lanes MR consecutive
 * kdim taps (zero-padded); K rows are contiguous along kdim so this is a
 * straight strided copy. Shared read-only by all workers. */
static void convb_pack_Kt(const float *restrict K, float *restrict Kt,
                          int out_c, int kdim) {
    const int MR = TK_CONV_MR;
    for (int kd0 = 0; kd0 < kdim; kd0 += MR) {
        const int m = (kdim - kd0 < MR) ? kdim - kd0 : MR;
        float *restrict dst = Kt + (size_t)(kd0 / MR) * out_c * MR;
        for (int oc = 0; oc < out_c; oc++) {
            const float *restrict kr = K + (size_t)oc * kdim + kd0;
            for (int i = 0; i < m; i++)  *dst++ = kr[i];
            for (int i = m; i < MR; i++) *dst++ = 0.0f;
        }
    }
}

typedef struct {
    const float *dZ, *Kt;
    float *dX, *B3;              /* B3: one out_c*NR slice per worker */
    tk_conv_geom g;
} tk_convb_dx_ctx;

/* dX for samples [s0, s1): per NR-patch panel, pack dZ_s columns (contiguous
 * copies), run the K^T GEMM one MR-tap tile at a time, and col2im-scatter
 * each tile into dX while it is register/L1 hot. Samples are worker-owned,
 * so overlapping-patch scatters never race. */
static void convb_dx_worker(void *pv, int s0, int s1, int worker) {
    const tk_convb_dx_ctx *c = (const tk_convb_dx_ctx *)pv;
    const tk_conv_geom *g = &c->g;
    const int MR = TK_CONV_MR, NR = TK_CONV_NR;
    const int khw = g->kh * g->kw;
    float *B3 = c->B3 + (size_t)worker * g->out_c * NR;
    for (int s = s0; s < s1; s++) {
        const float *restrict dzs = c->dZ + (size_t)s * g->out_sz;
        float *restrict dxs = c->dX + (size_t)s * g->in_sz;
        memset(dxs, 0, g->in_sz * sizeof(float));
        for (int p0 = 0; p0 < g->npatch; p0 += NR) {
            const int nf = (g->npatch - p0 < NR) ? g->npatch - p0 : NR;
            for (int oc = 0; oc < g->out_c; oc++) {
                const float *restrict src = dzs + (size_t)oc * g->npatch + p0;
                float *restrict d = B3 + (size_t)oc * NR;
                for (int t = 0; t < nf; t++)  d[t] = src[t];
                for (int t = nf; t < NR; t++) d[t] = 0.0f;
            }
            /* The panel's patches split into runs sharing an output row, so
             * the scatter below becomes contiguous clipped adds into one dX
             * row per (run, tap) -- per-element index math + bounds tests
             * measured ~57% of the whole dX phase (`sample`). */
            int run_t0[TK_CONV_NR], run_len[TK_CONV_NR];
            int run_iy0[TK_CONV_NR], run_ixb[TK_CONV_NR], nruns = 0;
            for (int t = 0; t < nf; nruns++) {
                const int p = p0 + t;
                const int oy = p / g->ow, ox = p % g->ow;
                int len = g->ow - ox;
                if (len > nf - t) len = nf - t;
                run_t0[nruns] = t; run_len[nruns] = len;
                run_iy0[nruns] = oy * g->stride - g->pad;
                run_ixb[nruns] = ox * g->stride - g->pad;
                t += len;
            }
            for (int kd0 = 0; kd0 < g->kdim; kd0 += MR) {
                const int m = (g->kdim - kd0 < MR) ? g->kdim - kd0 : MR;
                float Ct[TK_CONV_MR * TK_CONV_NR];
                convg_kern(g->out_c,
                           c->Kt + (size_t)(kd0 / MR) * g->out_c * MR,
                           B3, Ct);
                for (int r = 0; r < nruns; r++) {       /* col2im scatter */
                    const int t0 = run_t0[r], len = run_len[r];
                    for (int i = 0; i < m; i++) {
                        const int kd = kd0 + i;
                        const int ch = kd / khw, rem = kd % khw;
                        const int iy = run_iy0[r] + rem / g->kw;
                        if (iy < 0 || iy >= g->in_h) continue;
                        const int kx = rem % g->kw;
                        float *restrict dst =
                            dxs + ((size_t)ch * g->in_h + iy) * g->in_w;
                        const float *restrict src = Ct + (size_t)i * NR + t0;
                        if (g->stride == 1) {
                            const int lo = run_ixb[r] + kx;
                            const int a = lo < 0 ? -lo : 0;
                            const int b = (lo + len > g->in_w) ? g->in_w - lo
                                                               : len;
                            for (int t = a; t < b; t++) dst[lo + t] += src[t];
                        } else {
                            for (int t = 0; t < len; t++) {
                                const int ix = run_ixb[r] + t * g->stride + kx;
                                if (ix >= 0 && ix < g->in_w) dst[ix] += src[t];
                            }
                        }
                    }
                }
            }
        }
    }
}

/* --- a single output channel ----------------------------------------------
 * A tile is MR channels tall, so here most of it would be empty, and laying the
 * patches out for it costs more than the convolution. Nothing is packed instead:
 * every tap adds a scaled, shifted input row to an output row. Taps are applied
 * in the order of the GEMM, so forward gives the same bits. Stride 1 only. */
static int single_output(const tk_conv_geom *g) {
    return g->out_c == 1 && g->stride == 1;
}

typedef struct { const float *row; int shift; float w; } tk_tap;

/* d[i] += sum_t w * row[i + shift] over the taps whose pixel is inside [0, len). */
static void add_taps(float *restrict d, int n, const tk_tap *taps, int m, int len) {
    int lo = 0, hi = n;                           /* where every tap is inside */
    for (int t = 0; t < m; t++) {
        if (-taps[t].shift > lo) lo = -taps[t].shift;
        if (len - taps[t].shift < hi) hi = len - taps[t].shift;
    }
    if (hi < lo) hi = lo;
    for (int t = 0; t < m; t++) {                 /* the two ends, tap by tap */
        const int shift = taps[t].shift;
        const int last = len - shift < n ? len - shift : n;
        for (int i = shift < 0 ? -shift : 0; i < lo && i < last; i++)
            d[i] = TK__MADD(d[i], taps[t].w, taps[t].row[i + shift]);
        for (int i = hi > -shift ? hi : -shift; i < last; i++)
            d[i] = TK__MADD(d[i], taps[t].w, taps[t].row[i + shift]);
    }
    if (hi == lo) return;
    for (int t = 0; t < m; t += TK_AXPY_RUN) {
        const float *v[TK_AXPY_RUN];
        float g[TK_AXPY_RUN];
        const int k = m - t < TK_AXPY_RUN ? m - t : TK_AXPY_RUN;
        for (int j = 0; j < k; j++) {
            v[j] = taps[t + j].row + lo + taps[t + j].shift;
            g[j] = taps[t + j].w;
        }
        axpy_terms(d + lo, v, g, k, hi - lo);
    }
}

typedef struct {
    const float *X, *K, *bias;
    float *Z, *Y;
    tk_tap *taps;                /* kdim per worker */
    tk_conv_geom g;
    tk_activation_t act;
} tk_conv_single_ctx;

static void conv_single_fwd_worker(void *pv, int s0, int s1, int worker) {
    const tk_conv_single_ctx *c = (const tk_conv_single_ctx *)pv;
    const tk_conv_geom *g = &c->g;
    tk_tap *taps = c->taps + (size_t)worker * g->kdim;
    for (int s = s0; s < s1; s++)
        for (int oy = 0; oy < g->oh; oy++) {
            const size_t at = (size_t)s * g->out_sz + (size_t)oy * g->ow;
            const float *k = c->K;
            int m = 0;
            for (int ic = 0; ic < g->in_c; ic++)
                for (int ky = 0; ky < g->kh; ky++, k += g->kw) {
                    const int iy = oy + ky - g->pad;
                    if (iy < 0 || iy >= g->in_h) continue;
                    const float *row = c->X + (size_t)s * g->in_sz
                                     + ((size_t)ic * g->in_h + iy) * g->in_w;
                    for (int kx = 0; kx < g->kw; kx++)
                        taps[m++] = (tk_tap){ row, kx - g->pad, k[kx] };
                }
            float *restrict y = c->Y + at;
            memset(y, 0, (size_t)g->ow * sizeof(float));
            add_taps(y, g->ow, taps, m, g->in_w);
            const float b = c->bias ? c->bias[0] : 0.0f;
            for (int i = 0; i < g->ow; i++) y[i] += b;
            if (c->Z) memcpy(c->Z + at, y, (size_t)g->ow * sizeof(float));
            if (c->act == TK_ACT_RELU)
                for (int i = 0; i < g->ow; i++) y[i] = tk__relu(y[i]);
            else if (c->act != TK_ACT_IDENTITY)
                for (int i = 0; i < g->ow; i++) y[i] = tk_act_scalar(y[i], c->act);
        }
}

/* Returns 0 if scratch allocation failed. */
static int conv_fwd_single(const float *X, const float *K, const float *bias,
                           float *Z, float *Y, const tk_conv_geom *g,
                           tk_activation_t act, int T) {
    tk_tap *taps = malloc((size_t)T * g->kdim * sizeof *taps);
    if (!taps) return 0;
    tk_conv_single_ctx c = { X, K, bias, Z, Y, taps, *g, act };
    tk_parallel_for_shared(g->n, 1, T, conv_single_fwd_worker, &c);
    free(taps);
    return 1;
}

/* dK += dZ . X^T for g->n samples: a dot product per tap and pair of rows. */
static void conv_single_dk(const float *X, const float *dZ, float *dK,
                           const tk_conv_geom *g) {
    for (int k = 0; k < g->kdim; k++) {
        const int kx = k % g->kw, ky = k / g->kw % g->kh, ic = k / (g->kw * g->kh);
        const int shift = kx - g->pad;
        const int lo = shift < 0 ? -shift : 0;
        const int hi = g->in_w - shift < g->ow ? g->in_w - shift : g->ow;
        if (hi <= lo) continue;
        for (int s = 0; s < g->n; s++) {
            const float *x = X + (size_t)s * g->in_sz + (size_t)ic * g->in_h * g->in_w;
            const float *dz = dZ + (size_t)s * g->out_sz;
            for (int oy = 0; oy < g->oh; oy++) {
                const int iy = oy + ky - g->pad;
                if (iy < 0 || iy >= g->in_h) continue;
                dK[k] += tk__dot1_f32(dz + (size_t)oy * g->ow + lo,
                                      x + (size_t)iy * g->in_w + lo + shift, hi - lo);
            }
        }
    }
}

/* dX for g->n samples: the forward pass with rows and taps mirrored. */
static void conv_single_dx(const float *K, const float *dZ, float *dX,
                           const tk_conv_geom *g, tk_tap *taps) {
    for (int s = 0; s < g->n; s++)
        for (int p = 0; p < g->in_c * g->in_h; p++) {     /* input rows */
            const int ic = p / g->in_h, iy = p % g->in_h;
            const float *k = K + (size_t)ic * g->kh * g->kw;
            int m = 0;
            for (int ky = 0; ky < g->kh; ky++, k += g->kw) {
                const int oy = iy - ky + g->pad;
                if (oy < 0 || oy >= g->oh) continue;
                const float *row = dZ + (size_t)s * g->out_sz + (size_t)oy * g->ow;
                for (int kx = 0; kx < g->kw; kx++)
                    taps[m++] = (tk_tap){ row, g->pad - kx, k[kx] };
            }
            float *dx = dX + (size_t)s * g->in_sz + (size_t)p * g->in_w;
            memset(dx, 0, (size_t)g->in_w * sizeof(float));
            add_taps(dx, g->in_w, taps, m, g->ow);
        }
}

/* The batch is cut into this many groups of samples. dK is summed per group and
 * then over groups in order, so its bits depend on the batch but not on which
 * thread took which group, or on how many there are from two up. One thread adds
 * everything in a single pass. */
enum { TK_CONV_GROUPS = 16, TK_CONV_GROUPS_MIN_N = 8 };

typedef struct {
    const float *X, *K, *Z, *dY, *Kt;
    float *dK, *dX;
    float *dKs, *dbs;            /* dK of groups 1.., db of every group */
    float *dZ, *Ap, *Bp, *B3;    /* scratch, one slice per worker */
    tk_tap *taps;                /* the same, for a single output only */
    tk_conv_geom g;
    int group, mpad;             /* samples per group, out_c rounded up to MR */
    tk_activation_t act;
} tk_convb_group_ctx;

/* Samples [s0, s1), one group: the three passes above on a batch of its own. */
static void convb_group_worker(void *pv, int s0, int s1, int worker) {
    const tk_convb_group_ctx *c = (const tk_convb_group_ctx *)pv;
    const size_t in = (size_t)s0 * c->g.in_sz, out = (size_t)s0 * c->g.out_sz;
    const size_t ksz = (size_t)c->g.out_c * c->g.kdim, w = (size_t)worker;
    const int id = s0 / c->group;
    float *dK = id == 0 ? c->dK : c->dKs + (size_t)(id - 1) * ksz;
    float *db = c->dbs + (size_t)id * c->g.out_c;
    float *dZ = c->dZ + w * c->group * c->g.out_sz;
    tk_conv_geom g = c->g;
    g.n = s1 - s0;
    g.ncols = (long)g.n * g.npatch;

    memset(db, 0, (size_t)g.out_c * sizeof(float));
    tk_convb_dz_ctx dz = { c->Z + out, c->dY + out, dZ, db, g, c->act };
    convb_dz_worker(&dz, 0, g.n, 0);

    memset(dK, 0, ksz * sizeof(float));
    if (c->taps) {
        conv_single_dk(c->X + in, dZ, dK, &g);
        if (c->dX)
            conv_single_dx(c->K, dZ, c->dX + in, &g,
                        c->taps + w * g.kh * g.kw);
        return;
    }
    const int nchunks = (int)((g.ncols + TK_CONV_JC - 1) / TK_CONV_JC);
    tk_convb_dk_ctx dk = { c->X + in, dZ, dK, NULL,
                           c->Ap + w * c->mpad * TK_CONV_JC,
                           c->Bp + w * TK_CONV_PB * TK_CONV_NR * TK_CONV_JC,
                           g, TK_CONV_JC, nchunks, c->mpad };
    convb_dk_worker(&dk, 0, nchunks, 0);

    if (!c->dX) return;
    tk_convb_dx_ctx dx = { dZ, c->Kt, c->dX + in,
                           c->B3 + w * g.out_c * TK_CONV_NR, g };
    convb_dx_worker(&dx, 0, g.n, 0);
}

/* Backward in one wake-up instead of the three of conv_bwd_gemm. Returns 0 if
 * scratch allocation failed. */
static int conv_bwd_groups(const float *X, const float *K, const float *Z,
                           const float *dY, float *dK, float *db, float *dX,
                           const tk_conv_geom *g, tk_activation_t act, int T) {
    const int MR = TK_CONV_MR, NR = TK_CONV_NR;
    const int mpad = (g->out_c + MR - 1) / MR * MR;
    const int group = (g->n + TK_CONV_GROUPS - 1) / TK_CONV_GROUPS;
    const int groups = (g->n + group - 1) / group;
    const size_t ksz = (size_t)g->out_c * g->kdim;

    float *dZ  = malloc((size_t)T * group * g->out_sz * sizeof(float));
    float *dKs = malloc(((groups - 1) * ksz + (size_t)groups * g->out_c) * sizeof(float));
    float *Ap  = malloc((size_t)T * (mpad + TK_CONV_PB * NR) * TK_CONV_JC * sizeof(float));
    tk_tap *taps = NULL;
    if (single_output(g))
        taps = malloc((size_t)T * g->kh * g->kw * sizeof *taps);
    float *Kt = NULL, *B3 = NULL;
    if (dX) {
        Kt = malloc((size_t)((g->kdim + MR - 1) / MR) * MR * g->out_c * sizeof(float));
        B3 = malloc((size_t)T * g->out_c * NR * sizeof(float));
    }
    const int ok = dZ && dKs && Ap && (!dX || (Kt && B3));
    if (ok) {
        if (dX) convb_pack_Kt(K, Kt, g->out_c, g->kdim);
        float *dbs = dKs + (groups - 1) * ksz;
        tk_convb_group_ctx c = { X, K, Z, dY, Kt, dK, dX, dKs, dbs, dZ, Ap,
                                 Ap + (size_t)T * mpad * TK_CONV_JC, B3, taps,
                                 *g, group, mpad, act };
        tk_parallel_for_shared(g->n, group, T, convb_group_worker, &c);
        for (int i = 0; i < groups - 1; i++) {
            const float *restrict part = dKs + (size_t)i * ksz;
            for (size_t k = 0; k < ksz; k++) dK[k] += part[k];
        }
        if (db) {
            memcpy(db, dbs, (size_t)g->out_c * sizeof(float));
            for (int i = 1; i < groups; i++)
                for (int o = 0; o < g->out_c; o++) db[o] += dbs[(size_t)i * g->out_c + o];
        }
    }
    free(dZ); free(dKs); free(Ap); free(taps); free(Kt); free(B3);
    return ok;
}

/* Whole-batch GEMM backward. Returns 0 if scratch allocation failed (caller
 * falls back to the per-sample path). */
static int conv_bwd_gemm(const float *X, const float *K, const float *Z,
                         const float *dY, float *dK, float *db, float *dX,
                         const tk_conv_geom *g, tk_activation_t act, int T) {
    const int MR = TK_CONV_MR, NR = TK_CONV_NR;
    const int mpad = (g->out_c + MR - 1) / MR * MR;
    const int ktpanels = (g->kdim + MR - 1) / MR;
    const size_t ksz = (size_t)g->out_c * g->kdim;

    float *dZ  = malloc((size_t)g->n * g->out_sz * sizeof(float));
    /* dK in place where possible; otherwise worker 0 uses dK itself and the
     * rest get private copies. */
    const int by_taps = T > 1 && g->kdim >= TK_CONV_TAP_SPLIT * T;
    const size_t copies = by_taps ? 0 : (size_t)(T - 1);
    float *part = calloc(copies * ksz + (db ? (size_t)T * g->out_c : 0) + 1,
                         sizeof(float));
    /* dzT pack (mpad x JC per worker) + one colsT pack burst
     * (PB*NR x JC per worker), one allocation. */
    float *Ap  = malloc((size_t)T * (mpad + TK_CONV_PB * NR) * TK_CONV_JC
                        * sizeof(float));
    float *Kt = NULL, *B3 = NULL;
    if (dX) {
        Kt = malloc((size_t)ktpanels * MR * g->out_c * sizeof(float));
        B3 = malloc((size_t)T * g->out_c * NR * sizeof(float));
    }
    if (!dZ || !part || !Ap || (dX && (!Kt || !B3))) {
        free(dZ); free(part); free(Ap); free(Kt); free(B3);
        return 0;
    }
    float *dbp = db ? part + copies * ksz : NULL;

    /* pass 1: dZ = dY * act'(Z), db partials (samples split, no races) */
    tk_convb_dz_ctx cz = { Z, dY, dZ, dbp, *g, act };
    if (T > 1) tk_parallel_for_n(g->n, 1, T, convb_dz_worker, &cz);
    else       convb_dz_worker(&cz, 0, g->n, 0);

    /* pass 2: dK over column chunks, per-worker partials + reduction */
    int nchunks = (int)((g->ncols + TK_CONV_JC - 1) / TK_CONV_JC), jc = TK_CONV_JC;
    if (T > 1 && !by_taps && nchunks < 8 * T) {          /* few chunks: same number for everyone */
        nchunks = (nchunks + T - 1) / T * T;
        jc = (int)((g->ncols + nchunks - 1) / nchunks);
        nchunks = (int)((g->ncols + jc - 1) / jc);
    }
    tk_convb_dk_ctx ck = { X, dZ, dK, part, Ap,
                           Ap + (size_t)T * mpad * TK_CONV_JC, *g, jc, nchunks, mpad };
    memset(dK, 0, ksz * sizeof(float));
    if (by_taps)    tk_parallel_for_n(g->kdim, NR, T, convb_dk_tap_worker, &ck);
    else if (T > 1) tk_parallel_for_n(nchunks, 1, T, convb_dk_worker, &ck);
    else            convb_dk_worker(&ck, 0, nchunks, 0);

    for (size_t t = 0; t < copies; t++) {
        const float *pt = part + t * ksz;
        for (size_t k = 0; k < ksz; k++) dK[k] += pt[k];
    }
    if (db) {
        memcpy(db, dbp, (size_t)g->out_c * sizeof(float));
        for (int t = 1; t < T; t++) {
            const float *pt = dbp + (size_t)t * g->out_c;
            for (int i = 0; i < g->out_c; i++) db[i] += pt[i];
        }
    }

    /* pass 3: dX by sample ownership (col2im scatters stay private) */
    if (dX) {
        convb_pack_Kt(K, Kt, g->out_c, g->kdim);
        tk_convb_dx_ctx cx = { dZ, Kt, dX, B3, *g };
        if (T > 1) tk_parallel_for_n(g->n, 1, T, convb_dx_worker, &cx);
        else       convb_dx_worker(&cx, 0, g->n, 0);
    }
    free(dZ); free(part); free(Ap); free(Kt); free(B3);
    return 1;
}

typedef struct {
    const float *X, *K, *bias;
    float *Z, *Y, *cols;         /* cols: one npatch*kdim slice per worker */
    int in_c, in_h, in_w, out_c, kh, kw, stride, pad, oh, ow;
    tk_activation_t act;
} tk_conv_fwd_ctx;

static void conv_fwd_worker(void *p, int s0, int s1, int worker) {
    const tk_conv_fwd_ctx *c = (const tk_conv_fwd_ctx *)p;
    const int npatch = c->oh * c->ow, kdim = c->in_c * c->kh * c->kw;
    const size_t in_sz = (size_t)c->in_c * c->in_h * c->in_w;
    const size_t out_sz = (size_t)c->out_c * npatch;
    float *cols = c->cols + (size_t)worker * npatch * kdim;
    for (int s = s0; s < s1; s++) {
        im2col(c->X + (size_t)s * in_sz, cols, c->in_c, c->in_h, c->in_w,
               c->kh, c->kw, c->stride, c->pad, c->oh, c->ow);
        conv_gemm(c->K, cols, c->bias,
                  c->Z ? c->Z + (size_t)s * out_sz : NULL,
                  c->Y + (size_t)s * out_sz,
                  c->out_c, npatch, kdim, c->act);
    }
}

static void conv_forward(const float *X, const float *K, const float *bias,
                         float *Z, float *Y,
                         int n, int in_c, int in_h, int in_w,
                         int out_c, int kh, int kw,
                         int stride, int pad, int act, int threads) {
    const int oh = tk_conv2d_out_dim(in_h, kh, stride, pad);
    const int ow = tk_conv2d_out_dim(in_w, kw, stride, pad);
    if (n <= 0 || in_c <= 0 || out_c <= 0 || oh <= 0 || ow <= 0) return;
    if (tk_sme_conv_forward(X, K, bias, Z, Y, n, in_c, in_h, in_w, out_c, kh, kw,
                            stride, pad, act, threads))
        return;
    const int npatch = oh * ow, kdim = in_c * kh * kw;
    const size_t work = (size_t)n * out_c * npatch * kdim;   /* MACs per call */

    if (npatch >= TK_CONV_GEMM_MIN_PATCH) {       /* the usual case: batch GEMM */
        const tk_conv_geom g = conv_geom(n, in_c, in_h, in_w, out_c, kh, kw,
                                         stride, pad, oh, ow);
        const int Tg = tk_threads_for(work, TK_MT_FULL_CONV);
        if (single_output(&g)
            && conv_fwd_single(X, K, bias, Z, Y, &g, (tk_activation_t)act, Tg))
            return;
        if (conv_fwd_gemm(X, K, bias, Z, Y, &g, (tk_activation_t)act, Tg))
            return;                               /* else: alloc failed, fall through */
    }

    const int T = n > 1 ? tk_threads_for(work, TK_MT_FULL_CONV) : 1;
    float *cols = malloc((size_t)T * npatch * kdim * sizeof(float));
    if (!cols) {                                  /* no scratch: direct loops */
        conv_fwd_direct(X, K, bias, Z, Y, 0, n, in_c, in_h, in_w,
                        out_c, kh, kw, stride, pad, oh, ow,
                        (tk_activation_t)act);
        return;
    }
    tk_conv_fwd_ctx c = { X, K, bias, Z, Y, cols,
                          in_c, in_h, in_w, out_c, kh, kw, stride, pad,
                          oh, ow, (tk_activation_t)act };
    if (T > 1) tk_parallel_for_n(n, 1, T, conv_fwd_worker, &c);
    else       conv_fwd_worker(&c, 0, n, 0);
    free(cols);
}

void tk_conv2d_forward_f32(const float *X, const float *K, const float *bias,
                           float *Z, float *Y,
                           int n, int in_c, int in_h, int in_w,
                           int out_c, int kh, int kw,
                           int stride, int pad, int act) {
    conv_forward(X, K, bias, Z, Y, n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, act, 1);
}

void tk_conv2d_predict_f32(const float *X, const float *K, const float *bias, float *Y,
                           int n, int in_c, int in_h, int in_w,
                           int out_c, int kh, int kw,
                           int stride, int pad, int act) {
    /* Half the pool measured best: the M4 has one matrix unit per cluster of cores. */
    conv_forward(X, K, bias, NULL, Y, n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, act,
                 (tk_num_threads() + 1) / 2);
}

/* One sample's backward: dKp/dbp are ACCUMULATED into (worker-private or the
 * final buffers), dxs is written. cols/dz/dcol are per-worker scratch of
 * npatch*kdim, out_c*npatch and kdim floats. */
static void conv_bwd_sample(const float *restrict xs, const float *restrict K,
                            const float *restrict zs, const float *restrict dys,
                            float *restrict dKp, float *restrict dbp,
                            float *restrict dxs,
                            float *restrict cols, float *restrict dz,
                            float *restrict dcol,
                            int in_c, int in_h, int in_w, int out_c,
                            int kh, int kw, int stride, int pad,
                            int oh, int ow, tk_activation_t act) {
    const int npatch = oh * ow, kdim = in_c * kh * kw;
    im2col(xs, cols, in_c, in_h, in_w, kh, kw, stride, pad, oh, ow);

    for (int oc = 0; oc < out_c; oc++) {          /* dz = dy * act'(z), db */
        const float *restrict zr = zs + (size_t)oc * npatch;
        const float *restrict dyr = dys + (size_t)oc * npatch;
        float *restrict dzr = dz + (size_t)oc * npatch;
        float bsum = 0.0f;
        for (int p = 0; p < npatch; p++) {
            const float g = dyr[p] * tk_act_grad_scalar(zr[p], act);
            dzr[p] = g;
            bsum += g;
        }
        if (dbp) dbp[oc] += bsum;
    }

    for (int oc = 0; oc < out_c; oc++) {          /* dK += dz . im2col rows */
        const float *restrict dzr = dz + (size_t)oc * npatch;
        float *restrict dkr = dKp + (size_t)oc * kdim;
        for (int p = 0; p < npatch; p++) {
            const float g = dzr[p];
            if (g == 0.0f) continue;              /* dead relu patch */
            const float *restrict cp = cols + (size_t)p * kdim;
            for (int j = 0; j < kdim; j++) dkr[j] += g * cp[j];
        }
    }

    if (!dxs) return;
    memset(dxs, 0, (size_t)in_c * in_h * in_w * sizeof(float));
    for (int p = 0; p < npatch; p++) {            /* dX: col2im scatter */
        memset(dcol, 0, (size_t)kdim * sizeof(float));
        int any = 0;
        for (int oc = 0; oc < out_c; oc++) {      /* dcol = K^T dz[:, p] */
            const float g = dz[(size_t)oc * npatch + p];
            if (g == 0.0f) continue;
            any = 1;
            const float *restrict kr = K + (size_t)oc * kdim;
            for (int j = 0; j < kdim; j++) dcol[j] += g * kr[j];
        }
        if (!any) continue;
        const int oy = p / ow, ox = p % ow;
        const int iy0 = oy * stride - pad, ix0 = ox * stride - pad;
        const float *restrict d = dcol;
        for (int c = 0; c < in_c; c++) {
            float *restrict plane = dxs + (size_t)c * in_h * in_w;
            for (int ky = 0; ky < kh; ky++) {
                const int iy = iy0 + ky;
                for (int kx = 0; kx < kw; kx++, d++) {
                    const int ix = ix0 + kx;
                    if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w)
                        plane[(size_t)iy * in_w + ix] += *d;
                }
            }
        }
    }
}

/* Scratch-free backward fallback: bounds-checked direct loops, serial. */
static void conv_bwd_direct(const float *restrict X, const float *restrict K,
                            const float *restrict Z, const float *restrict dY,
                            float *restrict dK, float *restrict db,
                            float *restrict dX,
                            int n, int in_c, int in_h, int in_w,
                            int out_c, int kh, int kw, int stride, int pad,
                            int oh, int ow, tk_activation_t act) {
    const size_t in_sz = (size_t)in_c * in_h * in_w;
    const size_t out_sz = (size_t)out_c * oh * ow;
    const int kdim = in_c * kh * kw;
    memset(dK, 0, (size_t)out_c * kdim * sizeof(float));
    if (db) memset(db, 0, (size_t)out_c * sizeof(float));
    if (dX) memset(dX, 0, (size_t)n * in_sz * sizeof(float));
    for (int s = 0; s < n; s++) {
        const float *restrict xs = X + (size_t)s * in_sz;
        float *restrict dxs = dX ? dX + (size_t)s * in_sz : NULL;
        for (int oc = 0; oc < out_c; oc++) {
            const float *restrict kf = K + (size_t)oc * kdim;
            float *restrict dkf = dK + (size_t)oc * kdim;
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++) {
                    const size_t o = (size_t)s * out_sz
                                   + ((size_t)oc * oh + oy) * ow + ox;
                    const float g = dY[o] * tk_act_grad_scalar(Z[o], act);
                    if (db) db[oc] += g;
                    if (g == 0.0f) continue;
                    const int iy0 = oy * stride - pad, ix0 = ox * stride - pad;
                    for (int c = 0; c < in_c; c++)
                        for (int ky = 0; ky < kh; ky++) {
                            const int iy = iy0 + ky;
                            if (iy < 0 || iy >= in_h) continue;
                            for (int kx = 0; kx < kw; kx++) {
                                const int ix = ix0 + kx;
                                if (ix < 0 || ix >= in_w) continue;
                                const size_t kidx = ((size_t)c * kh + ky) * kw + kx;
                                const size_t xidx = ((size_t)c * in_h + iy) * in_w + ix;
                                dkf[kidx] += g * xs[xidx];
                                if (dxs) dxs[xidx] += g * kf[kidx];
                            }
                        }
                }
        }
    }
}

typedef struct {
    const float *X, *K, *Z, *dY;
    float *dKp, *dbp, *dX;       /* dKp/dbp: one zeroed slice per worker */
    float *cols, *dz, *dcol;     /* per-worker scratch */
    int in_c, in_h, in_w, out_c, kh, kw, stride, pad, oh, ow;
    tk_activation_t act;
} tk_conv_bwd_ctx;

static void conv_bwd_worker(void *p, int s0, int s1, int worker) {
    const tk_conv_bwd_ctx *c = (const tk_conv_bwd_ctx *)p;
    const int npatch = c->oh * c->ow, kdim = c->in_c * c->kh * c->kw;
    const size_t in_sz = (size_t)c->in_c * c->in_h * c->in_w;
    const size_t out_sz = (size_t)c->out_c * npatch;
    float *dKp = c->dKp + (size_t)worker * c->out_c * kdim;
    float *dbp = c->dbp ? c->dbp + (size_t)worker * c->out_c : NULL;
    float *cols = c->cols + (size_t)worker * npatch * kdim;
    float *dz = c->dz + (size_t)worker * out_sz;
    float *dcol = c->dcol + (size_t)worker * kdim;
    for (int s = s0; s < s1; s++)
        conv_bwd_sample(c->X + (size_t)s * in_sz, c->K,
                        c->Z + (size_t)s * out_sz, c->dY + (size_t)s * out_sz,
                        dKp, dbp, c->dX ? c->dX + (size_t)s * in_sz : NULL,
                        cols, dz, dcol,
                        c->in_c, c->in_h, c->in_w, c->out_c,
                        c->kh, c->kw, c->stride, c->pad, c->oh, c->ow, c->act);
}

void tk_conv2d_backward_f32(const float *X, const float *K, const float *Z,
                            const float *dY,
                            float *dK, float *db, float *dX,
                            int n, int in_c, int in_h, int in_w,
                            int out_c, int kh, int kw,
                            int stride, int pad, int act) {
    const int oh = tk_conv2d_out_dim(in_h, kh, stride, pad);
    const int ow = tk_conv2d_out_dim(in_w, kw, stride, pad);
    if (in_c <= 0 || out_c <= 0 || kh <= 0 || kw <= 0) return;
    const int npatch = oh * ow, kdim = in_c * kh * kw;
    if (n <= 0 || npatch <= 0) {                  /* empty batch: zero sums */
        memset(dK, 0, (size_t)out_c * kdim * sizeof(float));
        if (db) memset(db, 0, (size_t)out_c * sizeof(float));
        if (dX && n > 0)
            memset(dX, 0, (size_t)n * in_c * in_h * in_w * sizeof(float));
        return;
    }
    if (tk_sme_conv_backward(X, K, Z, dY, dK, db, dX, n, in_c, in_h, in_w, out_c, kh, kw,
                             stride, pad, act))
        return;

    const size_t work = (size_t)n * out_c * npatch * kdim;

    if (npatch >= TK_CONV_GEMM_MIN_PATCH) {       /* the usual case: batch GEMM */
        const tk_conv_geom g = conv_geom(n, in_c, in_h, in_w, out_c, kh, kw,
                                         stride, pad, oh, ow);
        const int Tg = tk_threads_for(work, TK_MT_FULL_CONV);
        if (Tg > 1 && n >= TK_CONV_GROUPS_MIN_N
            && kdim < TK_CONV_TAP_SPLIT * Tg
            && conv_bwd_groups(X, K, Z, dY, dK, db, dX, &g,
                               (tk_activation_t)act, Tg))
            return;
        if (conv_bwd_gemm(X, K, Z, dY, dK, db, dX, &g,
                          (tk_activation_t)act, Tg))
            return;                               /* else: alloc failed, fall through */
    }

    const int T = n > 1 ? tk_threads_for(work, TK_MT_FULL_CONV) : 1;
    /* Per-worker: im2col + dz + dcol scratch, and zeroed dK/db partials for
     * the batch-summed reduction (same pattern as tk_linear_backward's dx). */
    const size_t out_sz = (size_t)out_c * npatch;
    float *cols = malloc((size_t)T * ((size_t)npatch * kdim + out_sz + kdim)
                         * sizeof(float));
    float *part = calloc((size_t)T * ((size_t)out_c * kdim + (db ? out_c : 0)),
                         sizeof(float));
    if (!cols || !part) {
        free(cols); free(part);
        conv_bwd_direct(X, K, Z, dY, dK, db, dX, n, in_c, in_h, in_w,
                        out_c, kh, kw, stride, pad, oh, ow,
                        (tk_activation_t)act);
        return;
    }
    float *dz = cols + (size_t)T * npatch * kdim;
    float *dcol = dz + (size_t)T * out_sz;
    float *dbp = db ? part + (size_t)T * out_c * kdim : NULL;

    tk_conv_bwd_ctx c = { X, K, Z, dY, part, dbp, dX, cols, dz, dcol,
                          in_c, in_h, in_w, out_c, kh, kw, stride, pad,
                          oh, ow, (tk_activation_t)act };
    if (T > 1) tk_parallel_for_n(n, 1, T, conv_bwd_worker, &c);
    else       conv_bwd_worker(&c, 0, n, 0);

    memcpy(dK, part, (size_t)out_c * kdim * sizeof(float));
    for (int t = 1; t < T; t++) {                 /* reduce worker partials */
        const float *pt = part + (size_t)t * out_c * kdim;
        for (size_t j = 0; j < (size_t)out_c * kdim; j++) dK[j] += pt[j];
    }
    if (db) {
        memcpy(db, dbp, (size_t)out_c * sizeof(float));
        for (int t = 1; t < T; t++) {
            const float *pt = dbp + (size_t)t * out_c;
            for (int j = 0; j < out_c; j++) db[j] += pt[j];
        }
    }
    free(cols); free(part);
}

/* Window winner so far (m, k) against the next value: the first maximum wins,
 * and a nan beats any number, so a diverged activation is not pooled away. */
#define TK__POOL_TAKE(v, m) (!((v) <= (m)) & !isnan(m))

/* 2x2 stride 2, the window nearly every network uses. Straight-line selects, so
 * the compiler turns the row into de-interleaving loads and compares. */
static void pool_row_2x2(const float *restrict r0, const float *restrict r1,
                         float *restrict y, int32_t *restrict am,
                         int ow, int base, int in_w) {
    for (int ox = 0; ox < ow; ox++) {
        const float b = r0[2 * ox + 1], c = r1[2 * ox], d = r1[2 * ox + 1];
        float m = r0[2 * ox];
        int32_t k = 0;
        int t = TK__POOL_TAKE(b, m); m = t ? b : m; k = t ? 1 : k;
        t = TK__POOL_TAKE(c, m);     m = t ? c : m; k = t ? in_w : k;
        t = TK__POOL_TAKE(d, m);     m = t ? d : m; k = t ? in_w + 1 : k;
        y[ox] = m;
        if (am) am[ox] = base + 2 * ox + k;
    }
}

/* The winner of any other window: its place, and its value in *top. `nan`: the plane
 * holds one, so look for it; otherwise the plain comparison is enough and compiles to
 * selects. */
static inline int pool_winner(const float *restrict xp, int iy0, int ix0, int in_w,
                              int pool, int nan, float *top) {
    int best = iy0 * in_w + ix0;
    float m = xp[best];
    for (int py = 0; py < pool; py++) {
        const int base = (iy0 + py) * in_w + ix0;
        for (int px = 0; px < pool; px++)
            if (xp[base + px] > m) { m = xp[base + px]; best = base + px; }
    }
    for (int i = 0; nan && i < pool * pool; i++) {
        const int at = (iy0 + i / pool) * in_w + ix0 + i % pool;
        if (isnan(xp[at])) { m = xp[at]; best = at; break; }
    }
    *top = m;
    return best;
}

static void pool_plane(const float *restrict xp, float *restrict yp,
                       int32_t *restrict ap, int oh, int ow, int in_w,
                       int pool, int stride, int nan) {
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++) {
            const size_t at = (size_t)oy * ow + ox;
            const int best = pool_winner(xp, oy * stride, ox * stride, in_w, pool, nan, yp + at);
            if (ap) ap[at] = (int32_t)best;
        }
}

/* pool_row_2x2 on the way back: dy goes to the winner of each window, 0 to the rest. */
static void pool_row_2x2_back(const float *restrict r0, const float *restrict r1,
                              const float *restrict dy,
                              float *restrict d0, float *restrict d1, int ow) {
    for (int ox = 0; ox < ow; ox++) {
        const float b = r0[2 * ox + 1], c = r1[2 * ox], d = r1[2 * ox + 1];
        float m = r0[2 * ox];
        int32_t k = 0;
        int t = TK__POOL_TAKE(b, m); m = t ? b : m; k = t ? 1 : k;
        t = TK__POOL_TAKE(c, m);     m = t ? c : m; k = t ? 2 : k;
        t = TK__POOL_TAKE(d, m);     k = t ? 3 : k;
        const float g = dy[ox] + 0.0f;            /* no negative zeros */
        d0[2 * ox]     = k == 0 ? g : 0.0f;
        d0[2 * ox + 1] = k == 1 ? g : 0.0f;
        d1[2 * ox]     = k == 2 ? g : 0.0f;
        d1[2 * ox + 1] = k == 3 ? g : 0.0f;
    }
}

typedef struct {
    const float *X;
    float *Y;
    int32_t *argmax;
    int in_h, in_w, oh, ow, pool, stride;
} tk_pool_ctx;

static void pool_worker(void *p, int pl0, int pl1, int worker) {
    (void)worker;
    const tk_pool_ctx *c = (const tk_pool_ctx *)p;
    const size_t opix = (size_t)c->oh * c->ow;
    const int in_w = c->in_w, ipix = c->in_h * in_w;
    for (int pl = pl0; pl < pl1; pl++) {
        const float *restrict xp = c->X + (size_t)pl * ipix;
        float *restrict yp = c->Y + (size_t)pl * opix;
        int32_t *restrict ap = c->argmax ? c->argmax + (size_t)pl * opix : NULL;
        if (c->pool == 2 && c->stride == 2) {
            for (int oy = 0; oy < c->oh; oy++)
                pool_row_2x2(xp + 2 * oy * in_w, xp + (2 * oy + 1) * in_w,
                             yp + (size_t)oy * c->ow,
                             ap ? ap + (size_t)oy * c->ow : NULL,
                             c->ow, 2 * oy * in_w, in_w);
            continue;
        }
        int nan = 0;
        for (int i = 0; i < ipix; i++) nan |= xp[i] != xp[i];
        pool_plane(xp, yp, ap, c->oh, c->ow, in_w, c->pool, c->stride, nan);
    }
}

void tk_maxpool2d_f32(const float *X, float *Y, int32_t *argmax,
                      int n, int c, int in_h, int in_w,
                      int pool, int stride) {
    /* Floor semantics, no padding: a ragged right/bottom edge narrower than
     * the window is dropped (documented in conv.h). */
    const int oh = tk_conv2d_out_dim(in_h, pool, stride, 0);
    const int ow = tk_conv2d_out_dim(in_w, pool, stride, 0);
    if (n <= 0 || c <= 0 || oh <= 0 || ow <= 0) return;
    tk_pool_ctx ctx = { X, Y, argmax, in_h, in_w, oh, ow, pool, stride };
    const size_t work = (size_t)n * c * oh * ow * pool * pool;
    const int T = tk_threads_for(work, TK_MT_FULL_DENSE);
    if (T > 1) tk_parallel_for_n(n * c, 1, T, pool_worker, &ctx);
    else       pool_worker(&ctx, 0, n * c, 0);
}

typedef struct {
    const float *dY;
    const int32_t *argmax;
    float *dX;
    size_t ipix, opix;           /* pixels per input and output plane */
} tk_pool_bwd_ctx;

static void pool_bwd_worker(void *p, int pl0, int pl1, int worker) {
    (void)worker;
    const tk_pool_bwd_ctx *c = (const tk_pool_bwd_ctx *)p;
    for (int pl = pl0; pl < pl1; pl++) {
        const float *restrict dyp = c->dY + (size_t)pl * c->opix;
        const int32_t *restrict ap = c->argmax + (size_t)pl * c->opix;
        float *restrict dxp = c->dX + (size_t)pl * c->ipix;
        memset(dxp, 0, c->ipix * sizeof(float));
        for (size_t i = 0; i < c->opix; i++) dxp[ap[i]] += dyp[i];
    }
}

void tk_maxpool2d_backward_f32(const float *dY, const int32_t *argmax,
                               float *dX,
                               int n, int c, int in_h, int in_w,
                               int out_h, int out_w) {
    if (n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0) return;
    const size_t ipix = (size_t)in_h * in_w;
    const size_t opix = out_h > 0 && out_w > 0 ? (size_t)out_h * out_w : 0;
    tk_pool_bwd_ctx ctx = { dY, argmax, dX, ipix, opix };
    const int T = tk_threads_for((size_t)n * c * ipix, TK_MT_FULL_DENSE);
    if (T > 1) tk_parallel_for_n(n * c, 1, T, pool_bwd_worker, &ctx);
    else       pool_bwd_worker(&ctx, 0, n * c, 0);
}

typedef struct {
    const float *X, *dY;
    float *dX;
    int in_h, in_w, oh, ow, pool, stride;
} tk_pool_grad_ctx;

static void pool_grad_worker(void *p, int pl0, int pl1, int worker) {
    (void)worker;
    const tk_pool_grad_ctx *c = (const tk_pool_grad_ctx *)p;
    const int in_w = c->in_w, ow = c->ow;
    const size_t ipix = (size_t)c->in_h * in_w, opix = (size_t)c->oh * ow;
    for (int pl = pl0; pl < pl1; pl++) {
        const float *x = c->X + pl * ipix, *dy = c->dY + pl * opix;
        float *dx = c->dX + pl * ipix;
        if (c->pool == 2 && c->stride == 2) {
            for (int oy = 0; oy < c->oh; oy++) {
                float *d0 = dx + (size_t)2 * oy * in_w, *d1 = d0 + in_w;
                const float *r0 = x + (size_t)2 * oy * in_w;
                pool_row_2x2_back(r0, r0 + in_w, dy + (size_t)oy * ow, d0, d1, ow);
                if (in_w > 2 * ow) d0[2 * ow] = d1[2 * ow] = 0.0f;
            }
            memset(dx + (size_t)2 * c->oh * in_w, 0,
                   (size_t)(c->in_h - 2 * c->oh) * in_w * sizeof(float));
            continue;
        }
        memset(dx, 0, ipix * sizeof(float));
        int nan = 0;
        for (size_t i = 0; i < ipix; i++) nan |= x[i] != x[i];
        for (int oy = 0; oy < c->oh; oy++)
            for (int ox = 0; ox < ow; ox++) {
                float m;
                dx[pool_winner(x, oy * c->stride, ox * c->stride, in_w, c->pool, nan, &m)]
                    += dy[(size_t)oy * ow + ox];
            }
    }
}

void tk_maxpool2d_grad_f32(const float *X, const float *dY, float *dX,
                           int n, int c, int in_h, int in_w, int pool, int stride) {
    if (n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0) return;
    const int oh = tk_conv2d_out_dim(in_h, pool, stride, 0);
    const int ow = tk_conv2d_out_dim(in_w, pool, stride, 0);
    if (oh <= 0 || ow <= 0) {
        memset(dX, 0, (size_t)n * c * in_h * in_w * sizeof(float));
        return;
    }
    tk_pool_grad_ctx ctx = { X, dY, dX, in_h, in_w, oh, ow, pool, stride };
    const int T = tk_threads_for((size_t)n * c * oh * ow * pool * pool, TK_MT_FULL_DENSE);
    if (T > 1) tk_parallel_for_n(n * c, 1, T, pool_grad_worker, &ctx);
    else       pool_grad_worker(&ctx, 0, n * c, 0);
}

/* --- batched float32 dense head ------------------------------------------ */

/* One sample's four sums -> Z and Y, keeping only rows from `first` on. */
static inline void linb_fwd_store(const float r[4], const float *restrict bias,
                                  float *restrict Z, float *restrict Y,
                                  size_t at, int row, int first,
                                  tk_activation_t act) {
    for (int k = first; k < 4; k++) {
        const float z = r[k] + (bias ? bias[row + k] : 0.0f);
        if (Z) Z[at + row + k] = z;
        Y[at + row + k] = tk_act_scalar(z, act);
    }
}

/* Rows [row, row+4) against every sample; rows before `first` are recomputed
 * but not stored (see the leftover case below). */
static void linb_fwd_rows4(const float *restrict W, const float *restrict X,
                           const float *restrict bias,
                           float *restrict Z, float *restrict Y,
                           int row, int first, int n, int out_dim, int in_dim,
                           tk_activation_t act) {
    const float *restrict w = W + (size_t)row * in_dim;
    int s = 0;
#if defined(__aarch64__)
    for (; s + 2 <= n; s += 2) {
        float r[4], q[4];
        tk__dot4x2_f32(w, in_dim, X + (size_t)s * in_dim,
                       X + (size_t)(s + 1) * in_dim, r, q);
        linb_fwd_store(r, bias, Z, Y, (size_t)s * out_dim, row, first, act);
        linb_fwd_store(q, bias, Z, Y, (size_t)(s + 1) * out_dim, row, first, act);
    }
#endif
    for (; s < n; s++) {
        float r[4];
        tk__dot4_f32(w, in_dim, X + (size_t)s * in_dim, r);
        linb_fwd_store(r, bias, Z, Y, (size_t)s * out_dim, row, first, act);
    }
}

/* Rows [o0, o1) against all samples; sample-inner keeps the 4-row W block hot
 * in L1 across the batch, the gemm_range argument from ops.c. */
static void linb_fwd_range(const float *restrict W, const float *restrict X,
                           const float *restrict bias,
                           float *restrict Z, float *restrict Y,
                           int o0, int o1, int n, int out_dim, int in_dim,
                           tk_activation_t act) {
    int o = o0;
    for (; o + 4 <= o1; o += 4)
        linb_fwd_rows4(W, X, bias, Z, Y, o, 0, n, out_dim, in_dim, act);
    /* 1..3 rows left: compute the four rows ending at o1 and store the new
     * ones. The 4-row kernel is several times faster than a single-row dot, and
     * a row's result does not depend on where a thread's range ended. */
    if (o < o1 && o1 >= 4) {
        const int row = o1 - 4;
        linb_fwd_rows4(W, X, bias, Z, Y, row, o - row, n, out_dim, in_dim, act);
        return;
    }
    for (; o < o1; o++) {                         /* fewer than four outputs */
        const float *restrict wr = W + (size_t)o * in_dim;
        const float b = bias ? bias[o] : 0.0f;
        for (int s = 0; s < n; s++) {
            const float z = b + tk__dot1_f32(wr, X + (size_t)s * in_dim, in_dim);
            if (Z) Z[(size_t)s * out_dim + o] = z;
            Y[(size_t)s * out_dim + o] = tk_act_scalar(z, act);
        }
    }
}

typedef struct {
    const float *W, *X, *bias;
    float *Z, *Y;
    int n, out_dim, in_dim;
    tk_activation_t act;
} tk_linb_ctx;

static void linb_fwd_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const tk_linb_ctx *c = (const tk_linb_ctx *)p;
    linb_fwd_range(c->W, c->X, c->bias, c->Z, c->Y, o0, o1,
                   c->n, c->out_dim, c->in_dim, c->act);
}

void tk_linear_forward_batch_f32(const float *W, const float *X,
                                 const float *bias, float *Z, float *Y,
                                 int n, int out_dim, int in_dim, int act) {
    if (n <= 0 || out_dim <= 0) return;
    if (tk_sme_linear_forward(W, X, bias, Z, Y, n, out_dim, in_dim, act)) return;
    const int T = tk_threads_for((size_t)n * out_dim * in_dim, TK_MT_FULL_DENSE);
    if (T > 1) {
        tk_linb_ctx c = { W, X, bias, Z, Y, n, out_dim, in_dim,
                          (tk_activation_t)act };
        tk_parallel_for_n(out_dim, 4, T, linb_fwd_worker, &c);
        return;
    }
    linb_fwd_range(W, X, bias, Z, Y, 0, out_dim, n, out_dim, in_dim,
                   (tk_activation_t)act);
}

/* act'(z) inside the scalar loops below. The curved activations stay out of line:
 * inlined, their arithmetic took registers from the relu case too and made small
 * layers 25-35% slower. */
static __attribute__((noinline)) float curved_slope(float z, tk_activation_t act) {
    return tk_act_grad_scalar(z, act);
}
static inline float slope_of(float z, tk_activation_t act) {
    if (act == TK_ACT_RELU) return z <= 0.0f ? 0.0f : 1.0f;
    return act == TK_ACT_IDENTITY ? 1.0f : curved_slope(z, act);
}

/* dW rows [o0, o1) + db, summed over the batch (rows disjoint, no locking). */
static void linb_bwd_rows(const float *restrict X, const float *restrict Z,
                          const float *restrict dY,
                          float *restrict dW, float *restrict db,
                          int o0, int o1, int n, int out_dim, int in_dim,
                          tk_activation_t act, int add) {
    for (int o = o0; o < o1; o++) {
        float *restrict dwr = dW + (size_t)o * in_dim;
        if (!add) memset(dwr, 0, (size_t)in_dim * sizeof(float));
        float bsum = add && db ? db[o] : 0.0f;
        for (int s = 0; s < n; ) {
            const float *v[TK_AXPY_RUN];
            float g[TK_AXPY_RUN];
            const int end = n - s < TK_AXPY_RUN ? n : s + TK_AXPY_RUN;
            int m = 0;
            for (; s < end; s++) {
                const size_t at = (size_t)s * out_dim + o;
                const float gs = dY[at] * slope_of(Z[at], act);
                bsum += gs;
                if (gs == 0.0f) continue;
                g[m] = gs;
                v[m++] = X + (size_t)s * in_dim;
            }
            axpy_terms(dwr, v, g, m, in_dim);
        }
        if (db) db[o] = bsum;
    }
}

/* dX rows for samples [s0, s1) (samples disjoint; dz recomputed, cheap). */
static void linb_bwd_dx(const float *restrict W, const float *restrict Z,
                        const float *restrict dY, float *restrict dX,
                        int s0, int s1, int out_dim, int in_dim,
                        tk_activation_t act) {
    for (int s = s0; s < s1; s++) {
        float *restrict dxs = dX + (size_t)s * in_dim;
        memset(dxs, 0, (size_t)in_dim * sizeof(float));
        const size_t row = (size_t)s * out_dim;
        for (int o = 0; o < out_dim; ) {
            const float *v[TK_AXPY_RUN];
            float g[TK_AXPY_RUN];
            const int end = out_dim - o < TK_AXPY_RUN ? out_dim : o + TK_AXPY_RUN;
            int m = 0;
            for (; o < end; o++) {
                const float go = dY[row + o] * slope_of(Z[row + o], act);
                if (go == 0.0f) continue;
                g[m] = go;
                v[m++] = W + (size_t)o * in_dim;
            }
            axpy_terms(dxs, v, g, m, in_dim);
        }
    }
}

typedef struct {
    const float *W, *X, *Z, *dY;
    float *dW, *db, *dX;
    int n, out_dim, in_dim;
    tk_activation_t act;
    int add;
} tk_linb_bwd_ctx;

enum { TK_LINB_PIECES = 2 };     /* pieces per thread, for dW and for dX */

/* Both halves of the backward pass in one job: pieces [0, dw_pieces) are row
 * ranges of dW, the rest are sample ranges of dX. */
typedef struct {
    tk_linb_bwd_ctx pass;
    int dw_pieces, dx_pieces;
} tk_linb_bwd_job;

static int piece_start(int i, int pieces, int n) {
    return (int)((long long)i * n / pieces);
}

static void linb_bwd_worker(void *p, int begin, int end, int worker) {
    (void)worker;
    const tk_linb_bwd_job *job = (const tk_linb_bwd_job *)p;
    const tk_linb_bwd_ctx *c = &job->pass;
    for (int i = begin; i < end; i++) {
        if (i < job->dw_pieces) {
            linb_bwd_rows(c->X, c->Z, c->dY, c->dW, c->db,
                          piece_start(i, job->dw_pieces, c->out_dim),
                          piece_start(i + 1, job->dw_pieces, c->out_dim),
                          c->n, c->out_dim, c->in_dim, c->act, c->add);
        } else {
            const int k = i - job->dw_pieces;
            linb_bwd_dx(c->W, c->Z, c->dY, c->dX,
                        piece_start(k, job->dx_pieces, c->n),
                        piece_start(k + 1, job->dx_pieces, c->n),
                        c->out_dim, c->in_dim, c->act);
        }
    }
}

void tk_linear_backward_batch_f32(const float *W, const float *X,
                                  const float *Z, const float *dY,
                                  float *dW, float *db, float *dX,
                                  int n, int out_dim, int in_dim, int act) {
    tk_linear_backward_add(W, X, Z, dY, dW, db, dX, n, out_dim, in_dim, act, 0);
}

void tk_linear_backward_add(const float *W, const float *X,
                            const float *Z, const float *dY,
                            float *dW, float *db, float *dX,
                            int n, int out_dim, int in_dim, int act, int add) {
    if (out_dim <= 0 || in_dim <= 0) return;
    if (n <= 0) {                                 /* empty batch: zero sums */
        if (add) return;
        memset(dW, 0, (size_t)out_dim * in_dim * sizeof(float));
        if (db) memset(db, 0, (size_t)out_dim * sizeof(float));
        return;
    }
    if (tk_sme_linear_backward(W, X, Z, dY, dW, db, dX, n, out_dim, in_dim, act, add))
        return;
    /* dW and dX are one pass over the MACs each */
    const int T = tk_threads_for((size_t)n * out_dim * in_dim, TK_MT_FULL_DENSE / 2);
    if (T > 1) {
        const int pieces = TK_LINB_PIECES * T;
        tk_linb_bwd_job job = {
            { W, X, Z, dY, dW, db, dX, n, out_dim, in_dim, (tk_activation_t)act, add },
            pieces < out_dim ? pieces : out_dim,
            !dX ? 0 : pieces < n ? pieces : n,
        };
        tk_parallel_for_shared(job.dw_pieces + job.dx_pieces, 1, T,
                               linb_bwd_worker, &job);
        return;
    }
    linb_bwd_rows(X, Z, dY, dW, db, 0, out_dim, n, out_dim, in_dim,
                  (tk_activation_t)act, add);
    if (dX)
        linb_bwd_dx(W, Z, dY, dX, 0, n, out_dim, in_dim, (tk_activation_t)act);
}

/* Eight running values instead of one: the compiler may not reorder a plain maximum
 * or sum, so it computes them one by one. A nan may get lost in the maximum, but not
 * in the sum of the exponentials. */
static float row_max(const float *x, int n) {
    float v[8], m = x[0];
    for (int l = 0; l < 8; l++) v[l] = m;
    int j = 0;
    for (; j + 8 <= n; j += 8)
        for (int l = 0; l < 8; l++) v[l] = x[j + l] > v[l] ? x[j + l] : v[l];
    for (int l = 0; l < 8; l++) if (v[l] > m) m = v[l];
    for (; j < n; j++) if (x[j] > m) m = x[j];
    return m;
}
static float row_sum(const float *x, int n) {
    float v[8] = { 0 }, sum = 0.0f;
    int j = 0;
    for (; j + 8 <= n; j += 8)
        for (int l = 0; l < 8; l++) v[l] += x[j + l];
    for (int l = 0; l < 8; l++) sum += v[l];
    for (; j < n; j++) sum += x[j];
    return sum;
}

float tk_softmax_xent_f32(const float *logits, const int32_t *labels,
                          float *dlogits, int n, int classes) {
    if (n <= 0 || classes <= 0) return 0.0f;
    for (int s = 0; s < n; s++)                   /* checked before any write */
        if (labels[s] < 0 || labels[s] >= classes) return NAN;
    const float invn = 1.0f / (float)n;
    double sum = 0.0;                             /* mean over n: f64 keeps it exact */
    for (int s = 0; s < n; s++) {
        const float *restrict row = logits + (size_t)s * classes;
        float *restrict drow = dlogits + (size_t)s * classes;
        const float m = row_max(row, classes);
        for (int j = 0; j < classes; j++) drow[j] = tk__exp(row[j] - m);
        const float den = row_sum(drow, classes), scale = invn / den;
        const int y = (int)labels[s];
        for (int j = 0; j < classes; j++) drow[j] *= scale;
        drow[y] -= invn;
        sum += (double)(logf(den) - (row[y] - m));
    }
    return (float)(sum / n);
}

typedef struct { float *W; const float *dW; float lr; } tk_sgd_ctx;

static void sgd_worker(void *p, int b, int e, int worker) {
    (void)worker;
    const tk_sgd_ctx *c = (const tk_sgd_ctx *)p;
    float *restrict W = c->W;
    const float *restrict dW = c->dW;
    const float lr = c->lr;
    for (int i = b; i < e; i++) W[i] -= lr * dW[i];
}

void tk_sgd_update_f32(float *W, const float *dW, int n, float lr) {
    tk_sgd_ctx c = { W, dW, lr };
    const int T = tk_threads_for((size_t)(n > 0 ? n : 0), TK_MT_FULL_GEMV / 2);
    if (T > 1) tk_parallel_for_n(n, 16, T, sgd_worker, &c);
    else       sgd_worker(&c, 0, n, 0);
}

void tk_sgd_update_list_f32(float *const *Ws, const float *const *dWs,
                            const int *ns, int count, float lr) {
    for (int i = 0; i < count; i++)
        tk_sgd_update_f32(Ws[i], dWs[i], ns[i], lr);
}

typedef struct { float *W; const float *dW; float *v; float lr, momentum; } tk_momentum_ctx;

static void momentum_worker(void *p, int b, int e, int worker) {
    (void)worker;
    const tk_momentum_ctx *c = (const tk_momentum_ctx *)p;
    float *restrict W = c->W, *restrict v = c->v;
    const float *restrict g = c->dW;
    const float lr = c->lr, momentum = c->momentum;
    for (int i = b; i < e; i++) {
        v[i] = momentum * v[i] + g[i];
        W[i] -= lr * v[i];
    }
}

void tk_momentum_update_f32(float *W, const float *dW, float *v, int n,
                            float lr, float momentum) {
    tk_momentum_ctx c = { W, dW, v, lr, momentum };
    const int T = tk_threads_for((size_t)(n > 0 ? n : 0) * 2, TK_MT_FULL_GEMV);
    if (T > 1) tk_parallel_for_n(n, 16, T, momentum_worker, &c);
    else       momentum_worker(&c, 0, n, 0);
}

/* The running averages are float, or bfloat16 in half the memory. */
typedef struct {
    float *W; const float *dW; void *mean, *square;
    float rate, unbias, beta1, beta2, rest1, rest2, eps;
    uint32_t noise;
} tk_adam_ctx;

static void adam_worker(void *p, int b, int e, int worker) {
    (void)worker;
    const tk_adam_ctx c = *(const tk_adam_ctx *)p;
    float *restrict W = c.W, *restrict mean = c.mean, *restrict square = c.square;
    const float *restrict g = c.dW;
    for (int i = b; i < e; i++) {
        mean[i]   = c.beta1 * mean[i] + c.rest1 * g[i];
        square[i] = c.beta2 * square[i] + c.rest2 * g[i] * g[i];
        W[i] -= c.rate * mean[i] / (sqrtf(square[i]) * c.unbias + c.eps);
    }
}

/* Stochastic rounding (Gupta et al., 2015): up as often as the lost bits say. The
 * average of squares falls by a thousandth per step, less than a bf16 digit, and
 * rounded to nearest it would stay where it is. The noise is a Weyl sequence. */
#define TK_WEYL 0x9E3779B1u
static inline tk_bf16_t bf16_round(float x, uint32_t noise) {
    return (tk_bf16_t)((tk__f2u(x) + (noise >> 16)) >> 16);
}

static void adam_bf16_worker(void *p, int b, int e, int worker) {
    (void)worker;
    const tk_adam_ctx c = *(const tk_adam_ctx *)p;
    float *restrict W = c.W;
    tk_bf16_t *restrict mean = c.mean, *restrict square = c.square;
    const float *restrict g = c.dW;
    uint32_t noise = c.noise + (uint32_t)b * TK_WEYL;
    for (int i = b; i < e; i++, noise += TK_WEYL) {
        const float m = c.beta1 * tk_bf16_to_float(mean[i]) + c.rest1 * g[i];
        const float s = c.beta2 * tk_bf16_to_float(square[i]) + c.rest2 * g[i] * g[i];
        mean[i]   = bf16_round(m, noise);
        square[i] = bf16_round(s, noise);
        W[i] -= c.rate * m / (sqrtf(s) * c.unbias + c.eps);
    }
}

static void adam_update(float *W, const float *dW, void *mean, void *square, int n, int step,
                        double lr, double beta1, double beta2, double eps,
                        void (*worker)(void *, int, int, int)) {
    /* The corrections for starting at zero go into the rate and the root. */
    tk_adam_ctx c = { W, dW, mean, square,
                      (float)(lr / (1.0 - pow(beta1, step))),
                      (float)(1.0 / sqrt(1.0 - pow(beta2, step))),
                      (float)beta1, (float)beta2,
                      (float)(1.0 - beta1), (float)(1.0 - beta2), (float)eps,
                      (uint32_t)step * 0xB5297A4Du };        /* other noise every step */
    const int T = tk_threads_for((size_t)(n > 0 ? n : 0) * 8, TK_MT_FULL_GEMV);
    if (T > 1) tk_parallel_for_n(n, 16, T, worker, &c);
    else       worker(&c, 0, n, 0);
}

void tk_adam_update_f32(float *W, const float *dW, float *mean, float *square, int n,
                        int step, double lr, double beta1, double beta2, double eps) {
    adam_update(W, dW, mean, square, n, step, lr, beta1, beta2, eps, adam_worker);
}

void tk_adam_update_bf16(float *W, const float *dW, uint16_t *mean, uint16_t *square, int n,
                         int step, double lr, double beta1, double beta2, double eps) {
    adam_update(W, dW, mean, square, n, step, lr, beta1, beta2, eps, adam_bf16_worker);
}

/* --- nearest-neighbor upsample ------------------------------------------- */

/* Forward: build each output row once by repeating every input value k
 * times, then memcpy it to the other k-1 rows of the block. The k==2 inner
 * loop is a pure interleave — clang vectorizes it; general k falls to a
 * small scalar loop. numpy's broadcast-assign form of this op measured
 * 4 GB/s against 74 GB/s contiguous copies (its 0-stride length-k axes sit
 * innermost and kill vectorization) — that gap is why this is C. */
static void ups_fwd_plane(const float *restrict x, float *restrict y,
                          int h, int w, int k) {
    const size_t ow = (size_t)w * k;
    for (int i = 0; i < h; i++) {
        const float *restrict xr = x + (size_t)i * w;
        float *restrict yr = y + (size_t)i * k * ow;
        if (k == 2) {
            for (int j = 0; j < w; j++) {
                const float v = xr[j];
                yr[2 * j] = v; yr[2 * j + 1] = v;
            }
        } else {
            for (int j = 0; j < w; j++) {
                const float v = xr[j];
                for (int a = 0; a < k; a++) yr[(size_t)j * k + a] = v;
            }
        }
        for (int r = 1; r < k; r++)
            memcpy(yr + (size_t)r * ow, yr, ow * sizeof(float));
    }
}

/* Backward (exact adjoint): dX[i][j] = sum of dY's k x k block. Sequential
 * loads, one store per input cell. numpy's fused np.sum(axis=(3,5)) form
 * measured 9x slower at these shapes (the length-k reduced axes interleave
 * with kept axes and degenerate its reduction iterator). */
static void ups_bwd_plane(const float *restrict dy, float *restrict dx,
                          int h, int w, int k) {
    const size_t ow = (size_t)w * k;
    for (int i = 0; i < h; i++) {
        float *restrict dr = dx + (size_t)i * w;
        const float *restrict base = dy + (size_t)i * k * ow;
        if (k == 2) {
            const float *restrict r0 = base, *restrict r1 = base + ow;
            for (int j = 0; j < w; j++)
                dr[j] = (r0[2 * j] + r0[2 * j + 1])
                      + (r1[2 * j] + r1[2 * j + 1]);
        } else {
            for (int j = 0; j < w; j++) {
                float s = 0.0f;
                for (int r = 0; r < k; r++) {
                    const float *restrict rr =
                        base + (size_t)r * ow + (size_t)j * k;
                    for (int a = 0; a < k; a++) s += rr[a];
                }
                dr[j] = s;
            }
        }
    }
}

typedef struct {
    const float *src;
    float *dst;
    int h, w, k, bwd;
} tk_ups_ctx;

static void ups_worker(void *p, int p0, int p1, int worker) {
    (void)worker;
    const tk_ups_ctx *c = (const tk_ups_ctx *)p;
    const size_t in_sz = (size_t)c->h * c->w;
    const size_t out_sz = in_sz * (size_t)c->k * c->k;
    for (int pl = p0; pl < p1; pl++) {
        if (c->bwd)
            ups_bwd_plane(c->src + (size_t)pl * out_sz,
                          c->dst + (size_t)pl * in_sz, c->h, c->w, c->k);
        else
            ups_fwd_plane(c->src + (size_t)pl * in_sz,
                          c->dst + (size_t)pl * out_sz, c->h, c->w, c->k);
    }
}

static void tk__upsample_run(const float *src, float *dst, int n, int c,
                             int h, int w, int k, int bwd) {
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || k <= 0) return;
    const int planes = n * c;
    tk_ups_ctx ctx = { src, dst, h, w, k, bwd };
    const size_t work = (size_t)planes * h * w * (size_t)k * k;
    const int T = tk_threads_for(work, TK_MT_FULL_CONV);
    if (T > 1)
        tk_parallel_for_n(planes, 1, T, ups_worker, &ctx);
    else
        ups_worker(&ctx, 0, planes, 0);
}

void tk_upsample2d_nearest_f32(const float *X, float *Y,
                               int n, int c, int h, int w, int k) {
    tk__upsample_run(X, Y, n, c, h, w, k, 0);
}

void tk_upsample2d_nearest_backward_f32(const float *dY, float *dX,
                                        int n, int c, int h, int w, int k) {
    tk__upsample_run(dY, dX, n, c, h, w, k, 1);
}

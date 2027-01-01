/* Gradient check for the CNN primitives (conv.h): analytic dK/db/dX vs a
 * central finite-difference of a scalar loss, plus maxpool backward, the
 * batched dense layer, and softmax-xent. Compiled at float32 (see Makefile
 * `testconv`) because finite differences need the precision. Loss is a fixed
 * random weighted sum L = sum_i coef[i] * Y[i], so dY = coef and the check
 * exercises the full act(conv(...)) composition. Same tolerance style as
 * test_backprop.c: max |numeric - analytic| over the gradient's scale. */
#include <stdio.h>
#include <stdarg.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include "conv.h"
#include "backprop.h"   /* tk_rng */

static int failures = 0;

static void check_ok(int ok, const char *fmt, ...) {
    va_list ap;
    if (!ok) failures++;
    printf("  [%s] ", ok ? "OK" : "!!");
    va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
    printf("\n");
}

static void fill_rand(float *v, size_t n, tk_rng *rng, float scale) {
    for (size_t i = 0; i < n; i++) v[i] = (tk_rng_f01(rng) - 0.5f) * scale;
}

/* Track max |num - ana| and the gradient scale (test_backprop.c's metric). */
typedef struct { float max_err, scale; } grad_stat;
static void stat_add(grad_stat *st, float num, float ana) {
    const float e = fabsf(num - ana);
    if (e > st->max_err) st->max_err = e;
    if (fabsf(ana) > st->scale) st->scale = fabsf(ana);
}
static float stat_rel(const grad_stat *st) { return st->max_err / st->scale; }

/* ---- conv2d ---------------------------------------------------------------
 * For each config: forward, analytic backward with dY = coef, then central
 * differences on every element of K, bias and X. */
typedef struct {
    int n, in_c, in_h, in_w, out_c, kh, kw, stride, pad;
    tk_activation_t act;
    const char *name;
} conv_cfg;

static float conv_loss(const float *X, const float *K, const float *b,
                       const float *coef, float *Y, const conv_cfg *cf,
                       size_t ysz) {
    tk_conv2d_forward_f32(X, K, b, NULL, Y, cf->n, cf->in_c, cf->in_h,
                          cf->in_w, cf->out_c, cf->kh, cf->kw,
                          cf->stride, cf->pad, cf->act);
    float L = 0.0f;
    for (size_t i = 0; i < ysz; i++) L += coef[i] * Y[i];
    return L;
}

static void check_conv(const conv_cfg *cf) {
    const int oh = tk_conv2d_out_dim(cf->in_h, cf->kh, cf->stride, cf->pad);
    const int ow = tk_conv2d_out_dim(cf->in_w, cf->kw, cf->stride, cf->pad);
    const size_t xsz = (size_t)cf->n * cf->in_c * cf->in_h * cf->in_w;
    const size_t ksz = (size_t)cf->out_c * cf->in_c * cf->kh * cf->kw;
    const size_t ysz = (size_t)cf->n * cf->out_c * oh * ow;

    float *X = malloc(xsz * sizeof(float)), *K = malloc(ksz * sizeof(float));
    float *b = malloc((size_t)cf->out_c * sizeof(float));
    float *Z = malloc(ysz * sizeof(float)), *Y = malloc(ysz * sizeof(float));
    float *coef = malloc(ysz * sizeof(float));
    float *dK = malloc(ksz * sizeof(float));
    float *db = malloc((size_t)cf->out_c * sizeof(float));
    float *dX = malloc(xsz * sizeof(float));
    if (!X || !K || !b || !Z || !Y || !coef || !dK || !db || !dX) {
        check_ok(0, "conv %s: alloc failed", cf->name);
        goto out;
    }
    tk_rng rng = tk_rng_seed(13);
    fill_rand(X, xsz, &rng, 2.0f);
    fill_rand(K, ksz, &rng, 1.0f);
    fill_rand(b, cf->out_c, &rng, 1.0f);
    fill_rand(coef, ysz, &rng, 2.0f);

    /* relu is non-differentiable at z == 0: nudge the offending channel's
     * bias until every pre-activation clears the kink by >> the FD step. */
    if (cf->act == TK_ACT_RELU) {
        const int npatch = (int)(ysz / ((size_t)cf->n * cf->out_c));
        for (int it = 0; it < 200; it++) {
            tk_conv2d_forward_f32(X, K, b, Z, Y, cf->n, cf->in_c, cf->in_h,
                                  cf->in_w, cf->out_c, cf->kh, cf->kw,
                                  cf->stride, cf->pad, TK_ACT_IDENTITY);
            size_t worst = 0;
            for (size_t i = 1; i < ysz; i++)
                if (fabsf(Z[i]) < fabsf(Z[worst])) worst = i;
            if (fabsf(Z[worst]) > 0.05f) break;
            b[(worst / npatch) % cf->out_c] += 0.11f;
        }
    }

    tk_conv2d_forward_f32(X, K, b, Z, Y, cf->n, cf->in_c, cf->in_h, cf->in_w,
                          cf->out_c, cf->kh, cf->kw, cf->stride, cf->pad,
                          cf->act);
    if (cf->act == TK_ACT_RELU) {
        float zmin = 1e9f;
        for (size_t i = 0; i < ysz; i++)
            if (fabsf(Z[i]) < zmin) zmin = fabsf(Z[i]);
        check_ok(zmin > 0.05f, "conv %s: relu z clear of kink (min |z| %.3f)",
                 cf->name, zmin);
    }
    tk_conv2d_backward_f32(X, K, Z, coef, dK, db, dX, cf->n, cf->in_c,
                           cf->in_h, cf->in_w, cf->out_c, cf->kh, cf->kw,
                           cf->stride, cf->pad, cf->act);

    const float h = 1e-3f;
    grad_stat sk = { 0.0f, 1e-6f }, sb = sk, sx = sk;
    for (size_t k = 0; k < ksz; k++) {
        const float k0 = K[k];
        K[k] = k0 + h; const float Lp = conv_loss(X, K, b, coef, Y, cf, ysz);
        K[k] = k0 - h; const float Lm = conv_loss(X, K, b, coef, Y, cf, ysz);
        K[k] = k0;
        stat_add(&sk, (Lp - Lm) / (2.0f * h), dK[k]);
    }
    for (int k = 0; k < cf->out_c; k++) {
        const float b0 = b[k];
        b[k] = b0 + h; const float Lp = conv_loss(X, K, b, coef, Y, cf, ysz);
        b[k] = b0 - h; const float Lm = conv_loss(X, K, b, coef, Y, cf, ysz);
        b[k] = b0;
        stat_add(&sb, (Lp - Lm) / (2.0f * h), db[k]);
    }
    for (size_t k = 0; k < xsz; k++) {
        const float x0 = X[k];
        X[k] = x0 + h; const float Lp = conv_loss(X, K, b, coef, Y, cf, ysz);
        X[k] = x0 - h; const float Lm = conv_loss(X, K, b, coef, Y, cf, ysz);
        X[k] = x0;
        stat_add(&sx, (Lp - Lm) / (2.0f * h), dX[k]);
    }
    check_ok(stat_rel(&sk) < 1e-2f && stat_rel(&sb) < 1e-2f
          && stat_rel(&sx) < 1e-2f,
          "gradcheck conv %-22s dK %.2e  db %.2e  dX %.2e",
          cf->name, stat_rel(&sk), stat_rel(&sb), stat_rel(&sx));
out:
    free(X); free(K); free(b); free(Z); free(Y); free(coef);
    free(dK); free(db); free(dX);
}

/* Forward against an independent naive direct conv (no im2col). */
static void test_conv_vs_naive(void) {
    enum { N = 2, IC = 3, IH = 6, IW = 5, OC = 4, KH = 3, KW = 2 };
    const int stride = 2, pad = 1;
    const int oh = tk_conv2d_out_dim(IH, KH, stride, pad);
    const int ow = tk_conv2d_out_dim(IW, KW, stride, pad);
    float X[N * IC * IH * IW], K[OC * IC * KH * KW], b[OC];
    float *Y = malloc((size_t)N * OC * oh * ow * sizeof(float));
    tk_rng rng = tk_rng_seed(29);
    fill_rand(X, sizeof X / sizeof *X, &rng, 2.0f);
    fill_rand(K, sizeof K / sizeof *K, &rng, 1.0f);
    fill_rand(b, OC, &rng, 1.0f);
    tk_conv2d_forward_f32(X, K, b, NULL, Y, N, IC, IH, IW, OC, KH, KW,
                          stride, pad, TK_ACT_IDENTITY);
    float max_err = 0.0f;
    for (int s = 0; s < N; s++)
        for (int oc = 0; oc < OC; oc++)
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++) {
                    float z = b[oc];
                    for (int c = 0; c < IC; c++)
                        for (int ky = 0; ky < KH; ky++)
                            for (int kx = 0; kx < KW; kx++) {
                                const int iy = oy * stride - pad + ky;
                                const int ix = ox * stride - pad + kx;
                                if (iy < 0 || iy >= IH || ix < 0 || ix >= IW) continue;
                                z += K[((oc * IC + c) * KH + ky) * KW + kx]
                                   * X[((s * IC + c) * IH + iy) * IW + ix];
                            }
                    const float got = Y[((s * OC + oc) * oh + oy) * ow + ox];
                    if (fabsf(got - z) > max_err) max_err = fabsf(got - z);
                }
    check_ok(max_err < 1e-4f, "conv forward == naive direct (max err %.2e)",
             max_err);
    free(Y);
}

/* Large shape (>= 2^24 MACs) so the batched-GEMM path dispatches; the small
 * gradcheck shapes above all take the per-sample path. Forward and backward
 * are cross-checked against independent naive direct loops (finite
 * differences would need ~150k forward passes here). Tolerances are relative
 * to the value scale: reduction order differs between the paths. */
static void test_conv_gemm_path_vs_naive(void) {
    enum { N = 4, IC = 32, IH = 24, IW = 24, OC = 48, KH = 3, KW = 3 };
    const int stride = 1, pad = 1;
    const int oh = tk_conv2d_out_dim(IH, KH, stride, pad);
    const int ow = tk_conv2d_out_dim(IW, KW, stride, pad);
    const int npatch = oh * ow, kdim = IC * KH * KW;
    const size_t xsz = (size_t)N * IC * IH * IW;
    const size_t ksz = (size_t)OC * kdim;
    const size_t ysz = (size_t)N * OC * npatch;

    float *X = malloc(xsz * sizeof(float)), *K = malloc(ksz * sizeof(float));
    float *b = malloc(OC * sizeof(float));
    float *Z = malloc(ysz * sizeof(float)), *Y = malloc(ysz * sizeof(float));
    float *Zr = malloc(ysz * sizeof(float));
    float *dY = malloc(ysz * sizeof(float));
    float *dK = malloc(ksz * sizeof(float)), *db = malloc(OC * sizeof(float));
    float *dX = malloc(xsz * sizeof(float));
    float *dKr = malloc(ksz * sizeof(float)), *dbr = malloc(OC * sizeof(float));
    float *dXr = malloc(xsz * sizeof(float));
    if (!X || !K || !b || !Z || !Y || !Zr || !dY || !dK || !db || !dX
        || !dKr || !dbr || !dXr) {
        check_ok(0, "conv gemm path: alloc failed");
        goto out;
    }
    tk_rng rng = tk_rng_seed(43);
    fill_rand(X, xsz, &rng, 2.0f);
    fill_rand(K, ksz, &rng, 0.5f);
    fill_rand(b, OC, &rng, 0.5f);
    fill_rand(dY, ysz, &rng, 1.0f);

    tk_conv2d_forward_f32(X, K, b, Z, Y, N, IC, IH, IW, OC, KH, KW,
                          stride, pad, TK_ACT_TANH);

    /* naive direct forward reference -> Zr */
    float zscale = 1e-6f;
    for (int s = 0; s < N; s++)
        for (int oc = 0; oc < OC; oc++)
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++) {
                    float z = b[oc];
                    for (int c = 0; c < IC; c++)
                        for (int ky = 0; ky < KH; ky++)
                            for (int kx = 0; kx < KW; kx++) {
                                const int iy = oy * stride - pad + ky;
                                const int ix = ox * stride - pad + kx;
                                if (iy < 0 || iy >= IH || ix < 0 || ix >= IW)
                                    continue;
                                z += K[((size_t)(oc * IC + c) * KH + ky) * KW + kx]
                                   * X[((size_t)(s * IC + c) * IH + iy) * IW + ix];
                            }
                    Zr[((size_t)(s * OC + oc) * oh + oy) * ow + ox] = z;
                    if (fabsf(z) > zscale) zscale = fabsf(z);
                }
    float zerr = 0.0f, yerr = 0.0f;
    for (size_t i = 0; i < ysz; i++) {
        const float e = fabsf(Z[i] - Zr[i]);
        if (e > zerr) zerr = e;
        const float ey = fabsf(Y[i] - tanhf(Zr[i]));
        if (ey > yerr) yerr = ey;
    }
    check_ok(zerr / zscale < 1e-5f && yerr < 1e-4f,
             "conv gemm-path forward == naive (Z rel %.2e, Y abs %.2e)",
             zerr / zscale, yerr);

    tk_conv2d_backward_f32(X, K, Z, dY, dK, db, dX, N, IC, IH, IW,
                           OC, KH, KW, stride, pad, TK_ACT_TANH);

    /* naive backward reference: dz = dY * tanh'(Z), then direct scatter */
    memset(dKr, 0, ksz * sizeof(float));
    memset(dbr, 0, OC * sizeof(float));
    memset(dXr, 0, xsz * sizeof(float));
    for (int s = 0; s < N; s++)
        for (int oc = 0; oc < OC; oc++)
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++) {
                    const size_t o = ((size_t)(s * OC + oc) * oh + oy) * ow + ox;
                    const float th = tanhf(Zr[o]);
                    const float g = dY[o] * (1.0f - th * th);
                    dbr[oc] += g;
                    for (int c = 0; c < IC; c++)
                        for (int ky = 0; ky < KH; ky++)
                            for (int kx = 0; kx < KW; kx++) {
                                const int iy = oy * stride - pad + ky;
                                const int ix = ox * stride - pad + kx;
                                if (iy < 0 || iy >= IH || ix < 0 || ix >= IW)
                                    continue;
                                const size_t ki = ((size_t)(oc * IC + c) * KH + ky) * KW + kx;
                                const size_t xi = ((size_t)(s * IC + c) * IH + iy) * IW + ix;
                                dKr[ki] += g * X[xi];
                                dXr[xi] += g * K[ki];
                            }
                }
    grad_stat sk = { 0.0f, 1e-6f }, sb = sk, sx = sk;
    for (size_t i = 0; i < ksz; i++) stat_add(&sk, dK[i], dKr[i]);
    for (int i = 0; i < OC; i++)     stat_add(&sb, db[i], dbr[i]);
    for (size_t i = 0; i < xsz; i++) stat_add(&sx, dX[i], dXr[i]);
    check_ok(stat_rel(&sk) < 1e-4f && stat_rel(&sb) < 1e-4f
          && stat_rel(&sx) < 1e-4f,
          "conv gemm-path backward == naive  dK %.2e  db %.2e  dX %.2e",
          stat_rel(&sk), stat_rel(&sb), stat_rel(&sx));
out:
    free(X); free(K); free(b); free(Z); free(Y); free(Zr); free(dY);
    free(dK); free(db); free(dX); free(dKr); free(dbr); free(dXr);
}

/* ---- maxpool: floor semantics, argmax scatter, FD through the pool ------- */
static void test_maxpool(void) {
    enum { N = 2, C = 3, IH = 5, IW = 7 };            /* ragged both edges */
    const int pool = 2, stride = 2;
    const int oh = tk_conv2d_out_dim(IH, pool, stride, 0);
    const int ow = tk_conv2d_out_dim(IW, pool, stride, 0);
    check_ok(oh == 2 && ow == 3, "maxpool floor semantics: 5x7/2 -> %dx%d "
             "(want 2x3, ragged edge dropped)", oh, ow);

    float X[N * C * IH * IW], Y[N * C * 2 * 3], coef[N * C * 2 * 3];
    float dX[N * C * IH * IW];
    int32_t am[N * C * 2 * 3];
    tk_rng rng = tk_rng_seed(31);
    fill_rand(X, sizeof X / sizeof *X, &rng, 2.0f);
    fill_rand(coef, sizeof coef / sizeof *coef, &rng, 2.0f);
    tk_maxpool2d_f32(X, Y, am, N, C, IH, IW, pool, stride);

    int ok = 1;                                        /* Y == X[argmax] */
    for (int pl = 0; pl < N * C; pl++)
        for (int i = 0; i < oh * ow; i++)
            ok &= Y[pl * oh * ow + i] == X[pl * IH * IW + am[pl * oh * ow + i]];
    check_ok(ok, "maxpool argmax points at the winning element");

    tk_maxpool2d_backward_f32(coef, am, dX, N, C, IH, IW, oh, ow);
    const float h = 1e-4f;                             /* small: don't flip winners */
    grad_stat st = { 0.0f, 1e-6f };
    for (size_t k = 0; k < sizeof X / sizeof *X; k++) {
        const float x0 = X[k];
        float Lp = 0.0f, Lm = 0.0f, Yt[N * C * 2 * 3];
        int32_t amt[N * C * 2 * 3];
        X[k] = x0 + h;
        tk_maxpool2d_f32(X, Yt, amt, N, C, IH, IW, pool, stride);
        for (size_t i = 0; i < sizeof Yt / sizeof *Yt; i++) Lp += coef[i] * Yt[i];
        X[k] = x0 - h;
        tk_maxpool2d_f32(X, Yt, amt, N, C, IH, IW, pool, stride);
        for (size_t i = 0; i < sizeof Yt / sizeof *Yt; i++) Lm += coef[i] * Yt[i];
        X[k] = x0;
        stat_add(&st, (Lp - Lm) / (2.0f * h), dX[k]);
    }
    check_ok(stat_rel(&st) < 1e-2f, "gradcheck maxpool dX %.2e", stat_rel(&st));

    /* overlapping windows (stride < pool) accumulate in the scatter */
    enum { OH3 = 2, OW3 = 2 };                         /* 3x3, pool 2, stride 1 */
    float X3[9] = { 0, 1, 2, 3, 9, 5, 6, 7, 8 };       /* center wins all 4 */
    float Y3[OH3 * OW3], dY3[OH3 * OW3] = { 1, 1, 1, 1 }, dX3[9];
    int32_t am3[OH3 * OW3];
    tk_maxpool2d_f32(X3, Y3, am3, 1, 1, 3, 3, 2, 1);
    tk_maxpool2d_backward_f32(dY3, am3, dX3, 1, 1, 3, 3, OH3, OW3);
    check_ok(dX3[4] == 4.0f && dX3[0] == 0.0f,
             "maxpool overlap accumulates (center got %.0f, want 4)", dX3[4]);
}

/* ---- batched dense head --------------------------------------------------- */
enum { LB_NS = 3, LB_OD = 4, LB_ID = 5 };

static float linb_loss(const float *W, const float *X, const float *b,
                       const float *coef, tk_activation_t act) {
    float Yt[LB_NS * LB_OD];
    tk_linear_forward_batch_f32(W, X, b, NULL, Yt, LB_NS, LB_OD, LB_ID, act);
    float L = 0.0f;
    for (int i = 0; i < LB_NS * LB_OD; i++) L += coef[i] * Yt[i];
    return L;
}

static void check_linear_batch(tk_activation_t act, const char *name) {
    enum { NS = LB_NS, OD = LB_OD, ID = LB_ID };
    float W[OD * ID], X[NS * ID], b[OD], Z[NS * OD], Y[NS * OD];
    float coef[NS * OD], dW[OD * ID], db[OD], dX[NS * ID];
    tk_rng rng = tk_rng_seed(17);
    fill_rand(W, OD * ID, &rng, 1.0f);
    fill_rand(X, NS * ID, &rng, 2.0f);
    fill_rand(b, OD, &rng, 1.0f);
    fill_rand(coef, NS * OD, &rng, 2.0f);

    if (act == TK_ACT_RELU) {       /* same kink-clearing nudge as check_conv */
        for (int it = 0; it < 200; it++) {
            tk_linear_forward_batch_f32(W, X, b, Z, Y, NS, OD, ID,
                                        TK_ACT_IDENTITY);
            int worst = 0;
            for (int i = 1; i < NS * OD; i++)
                if (fabsf(Z[i]) < fabsf(Z[worst])) worst = i;
            if (fabsf(Z[worst]) > 0.05f) break;
            b[worst % OD] += 0.11f;
        }
    }

    tk_linear_forward_batch_f32(W, X, b, Z, Y, NS, OD, ID, act);
    if (act == TK_ACT_RELU) {
        float zmin = 1e9f;
        for (int i = 0; i < NS * OD; i++)
            if (fabsf(Z[i]) < zmin) zmin = fabsf(Z[i]);
        check_ok(zmin > 0.05f, "linear_batch relu z clear of kink (%.3f)", zmin);
    }
    tk_linear_backward_batch_f32(W, X, Z, coef, dW, db, dX, NS, OD, ID, act);

    const float h = 1e-3f;
    grad_stat sw = { 0.0f, 1e-6f }, sb = sw, sx = sw;
    for (int k = 0; k < OD * ID; k++) {
        const float w0 = W[k];
        W[k] = w0 + h; const float Lp = linb_loss(W, X, b, coef, act);
        W[k] = w0 - h; const float Lm = linb_loss(W, X, b, coef, act);
        W[k] = w0;
        stat_add(&sw, (Lp - Lm) / (2.0f * h), dW[k]);
    }
    for (int k = 0; k < OD; k++) {
        const float b0 = b[k];
        b[k] = b0 + h; const float Lp = linb_loss(W, X, b, coef, act);
        b[k] = b0 - h; const float Lm = linb_loss(W, X, b, coef, act);
        b[k] = b0;
        stat_add(&sb, (Lp - Lm) / (2.0f * h), db[k]);
    }
    for (int k = 0; k < NS * ID; k++) {
        const float x0 = X[k];
        X[k] = x0 + h; const float Lp = linb_loss(W, X, b, coef, act);
        X[k] = x0 - h; const float Lm = linb_loss(W, X, b, coef, act);
        X[k] = x0;
        stat_add(&sx, (Lp - Lm) / (2.0f * h), dX[k]);
    }
    check_ok(stat_rel(&sw) < 1e-2f && stat_rel(&sb) < 1e-2f
          && stat_rel(&sx) < 1e-2f,
          "gradcheck linear_batch %-8s dW %.2e  db %.2e  dX %.2e",
          name, stat_rel(&sw), stat_rel(&sb), stat_rel(&sx));
}

/* ---- softmax + cross-entropy: dlogits vs FD of the returned loss --------- */
static void test_softmax_xent(void) {
    enum { NS = 4, CL = 5 };
    float logits[NS * CL], dl[NS * CL], tmp[NS * CL];
    int32_t labels[NS] = { 0, 3, 4, 2 };
    tk_rng rng = tk_rng_seed(23);
    fill_rand(logits, NS * CL, &rng, 6.0f);           /* wide range: stability */

    const float L = tk_softmax_xent_f32(logits, labels, dl, NS, CL);
    check_ok(isfinite(L) && L > 0.0f, "softmax_xent loss finite (%.4f)", L);

    float rowsum_err = 0.0f;      /* softmax rows sum to 1 => dlogits rows to 0 */
    for (int s = 0; s < NS; s++) {
        float rs = 0.0f;
        for (int j = 0; j < CL; j++) rs += dl[s * CL + j];
        if (fabsf(rs) > rowsum_err) rowsum_err = fabsf(rs);
    }
    check_ok(rowsum_err < 1e-6f, "softmax_xent dlogits rows sum to 0 (%.2e)",
             rowsum_err);

    const float h = 1e-3f;
    grad_stat st = { 0.0f, 1e-6f };
    for (int k = 0; k < NS * CL; k++) {
        const float l0 = logits[k];
        logits[k] = l0 + h;
        const float Lp = tk_softmax_xent_f32(logits, labels, tmp, NS, CL);
        logits[k] = l0 - h;
        const float Lm = tk_softmax_xent_f32(logits, labels, tmp, NS, CL);
        logits[k] = l0;
        stat_add(&st, (Lp - Lm) / (2.0f * h), dl[k]);
    }
    check_ok(stat_rel(&st) < 1e-2f, "gradcheck softmax_xent dlogits %.2e",
             stat_rel(&st));

    /* stability: huge logits must not overflow to inf/nan */
    float big[2 * 2] = { 1000.0f, -1000.0f, 500.0f, 499.0f };
    int32_t lb[2] = { 0, 1 };
    float dbig[4];
    const float Lb = tk_softmax_xent_f32(big, lb, dbig, 2, 2);
    check_ok(isfinite(Lb) && isfinite(dbig[0]) && isfinite(dbig[3]),
             "softmax_xent stable at logit 1000 (loss %.4f)", Lb);
}

static void test_sgd_update(void) {
    float W[3] = { 1.0f, -2.0f, 0.5f }, dW[3] = { 0.5f, -1.0f, 0.0f };
    tk_sgd_update_f32(W, dW, 3, 0.1f);
    check_ok(fabsf(W[0] - 0.95f) < 1e-7f && fabsf(W[1] + 1.9f) < 1e-7f
          && W[2] == 0.5f, "sgd_update_f32 matches closed form");
}

/* SGD sanity: one conv layer + softmax head must reduce the loss. */
static void test_conv_training_reduces_loss(void) {
    enum { N = 4, IC = 1, IH = 6, IW = 6, OC = 3, KH = 3, KW = 3, CL = 3 };
    const int oh = 4, ow = 4, FD = OC * oh * ow;
    float X[N * IC * IH * IW], K[OC * IC * KH * KW], kb[OC];
    float Z[N * FD], Y[N * FD];
    float W[CL * FD], wb[CL], Zl[N * CL], logits[N * CL], dlog[N * CL];
    float dK[OC * IC * KH * KW], dkb[OC], dW[CL * FD], dwb[CL], dY[N * FD];
    int32_t labels[N] = { 0, 1, 2, 1 };
    tk_rng rng = tk_rng_seed(5);
    fill_rand(X, N * IC * IH * IW, &rng, 2.0f);
    fill_rand(K, OC * IC * KH * KW, &rng, 0.5f);
    fill_rand(W, CL * FD, &rng, 0.2f);
    memset(kb, 0, sizeof kb); memset(wb, 0, sizeof wb);

    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 30; step++) {
        tk_conv2d_forward_f32(X, K, kb, Z, Y, N, IC, IH, IW, OC, KH, KW,
                              1, 0, TK_ACT_TANH);
        tk_linear_forward_batch_f32(W, Y, wb, Zl, logits, N, CL, FD,
                                    TK_ACT_IDENTITY);
        const float L = tk_softmax_xent_f32(logits, labels, dlog, N, CL);
        if (step == 0) first = L;
        last = L;
        tk_linear_backward_batch_f32(W, Y, Zl, dlog, dW, dwb, dY, N, CL, FD,
                                     TK_ACT_IDENTITY);
        tk_conv2d_backward_f32(X, K, Z, dY, dK, dkb, NULL, N, IC, IH, IW,
                               OC, KH, KW, 1, 0, TK_ACT_TANH);
        tk_sgd_update_f32(W, dW, CL * FD, 0.1f);
        tk_sgd_update_f32(wb, dwb, CL, 0.1f);
        tk_sgd_update_f32(K, dK, OC * IC * KH * KW, 0.1f);
        tk_sgd_update_f32(kb, dkb, OC, 0.1f);
    }
    check_ok(last < first, "conv+softmax SGD reduced loss %.4f -> %.4f",
             first, last);
}

/* ---- nearest-neighbor upsample: exact adjoint + degenerate k=1 -----------
 * tk_upsample2d_nearest_f32 is a LINEAR operator with no bias/activation, so
 * instead of a finite-difference gradient check (built for a scalar loss),
 * verify the defining property of its documented "exact adjoint" backward
 * directly: for any X, dY,
 *     <upsample(X), dY>  ==  <X, upsample_backward(dY)>
 * (the bilinear-form identity that makes a backward pass the TRUE adjoint of
 * its forward -- Griewank & Walther's reverse-mode definition). This is
 * exact arithmetic reorganization (the same products summed in a different
 * order), so the tolerance only needs to cover float64-accumulated summation
 * order, not any model error. conv.h documents k*k block-sum as the exact
 * adjoint; this is the first test that checks either half of this API at
 * all -- previously untested. */
static void test_upsample_adjoint(void) {
    printf("\nupsample2d_nearest: forward/backward exact adjoint <Y,dY>==<X,dX>:\n");
    enum { N = 2, C = 3, H = 5, W = 4 };
    for (int k = 2; k <= 3; k++) {
        const int oh = H * k, ow = W * k;
        float *X  = malloc((size_t)N * C * H * W * sizeof(float));
        float *Y  = malloc((size_t)N * C * oh * ow * sizeof(float));
        float *dY = malloc((size_t)N * C * oh * ow * sizeof(float));
        float *dX = malloc((size_t)N * C * H * W * sizeof(float));
        if (!X || !Y || !dY || !dX) { check_ok(0, "upsample k=%d: alloc failed", k); goto next; }
        tk_rng rng = tk_rng_seed(71 + k);
        fill_rand(X, (size_t)N * C * H * W, &rng, 2.0f);
        fill_rand(dY, (size_t)N * C * oh * ow, &rng, 2.0f);

        tk_upsample2d_nearest_f32(X, Y, N, C, H, W, k);
        tk_upsample2d_nearest_backward_f32(dY, dX, N, C, H, W, k);

        double lhs = 0.0, rhs = 0.0;
        for (size_t i = 0; i < (size_t)N * C * oh * ow; i++) lhs += (double)Y[i] * dY[i];
        for (size_t i = 0; i < (size_t)N * C * H * W; i++)   rhs += (double)X[i] * dX[i];
        double rel = fabs(lhs - rhs) / (fabs(lhs) > 1e-6 ? fabs(lhs) : 1e-6);
        check_ok(rel < 1e-5, "k=%d: <Y,dY>=%.6f <X,dX>=%.6f rel err %.2e", k, lhs, rhs, rel);

        /* forward sanity: every k x k output block repeats its source pixel */
        int shape_ok = 1;
        for (int pl = 0; pl < N * C && shape_ok; pl++)
            for (int i = 0; i < H && shape_ok; i++)
                for (int j = 0; j < W && shape_ok; j++) {
                    float src = X[(size_t)pl * H * W + i * W + j];
                    for (int a = 0; a < k && shape_ok; a++)
                        for (int b = 0; b < k && shape_ok; b++)
                            if (Y[(size_t)pl * oh * ow + (size_t)(i * k + a) * ow + (j * k + b)] != src)
                                shape_ok = 0;
                }
        check_ok(shape_ok, "k=%d: every output block repeats its source pixel", k);
next:
        free(X); free(Y); free(dY); free(dX);
    }

    /* k=1 is the identity (degenerate but legal) */
    float x1[6] = { 1, 2, 3, 4, 5, 6 }, y1[6], dy1[6] = { 1, 1, 1, 1, 1, 1 }, dx1[6];
    tk_upsample2d_nearest_f32(x1, y1, 1, 1, 2, 3, 1);
    tk_upsample2d_nearest_backward_f32(dy1, dx1, 1, 1, 2, 3, 1);
    int id_ok = 1;
    for (int i = 0; i < 6; i++) if (y1[i] != x1[i] || dx1[i] != dy1[i]) id_ok = 0;
    check_ok(id_ok, "k=1 upsample/backward is the identity");
}

/* ---- tk_sgd_update_list_f32 == per-tensor tk_sgd_update_f32 -------------- */
static void test_sgd_update_list(void) {
    printf("\ntk_sgd_update_list_f32 == per-tensor tk_sgd_update_f32:\n");
    float A[5] = { 1, 2, 3, 4, 5 }, dA[5] = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
    float B[3] = { -1, -2, -3 },    dB[3] = { 1, 1, 1 };
    float Aref[5], Bref[3];
    memcpy(Aref, A, sizeof A); memcpy(Bref, B, sizeof B);
    tk_sgd_update_f32(Aref, dA, 5, 0.1f);
    tk_sgd_update_f32(Bref, dB, 3, 0.1f);

    float *Ws[2] = { A, B };
    const float *dWs[2] = { dA, dB };
    int ns[2] = { 5, 3 };
    tk_sgd_update_list_f32(Ws, dWs, ns, 2, 0.1f);

    check_ok(memcmp(A, Aref, sizeof A) == 0 && memcmp(B, Bref, sizeof B) == 0,
             "list update matches per-tensor update for both tensors");
}

/* Leftover rows (out_dim % 4) share the 4-row kernel: row o must not depend on
 * how many rows follow it, and layers under four outputs must match a plain dot. */
static void test_dense_leftover_rows(void) {
    enum { N = 3, IN = 37, OMAX = 11 };
    float W[OMAX * IN], X[N * IN], b[OMAX], full[N * OMAX], Y[N * OMAX], Z[N * OMAX];
    tk_rng rng = tk_rng_seed(97);
    fill_rand(W, OMAX * IN, &rng, 1.0f);
    fill_rand(X, N * IN, &rng, 1.0f);
    fill_rand(b, OMAX, &rng, 1.0f);
    tk_linear_forward_batch_f32(W, X, b, NULL, full, N, OMAX, IN, TK_ACT_RELU);
    int same = 1; float worst = 0.0f;
    for (int out = 1; out <= OMAX; out++) {
        tk_linear_forward_batch_f32(W, X, b, Z, Y, N, out, IN, TK_ACT_RELU);
        for (int s = 0; s < N; s++)
            for (int o = 0; o < out; o++) {
                double ref = b[o];
                for (int i = 0; i < IN; i++) ref += (double)W[o * IN + i] * X[s * IN + i];
                const float e = fabsf((float)ref - Z[s * out + o]);
                if (e > worst) worst = e;
                if (out >= 4 && Y[s * out + o] != full[s * OMAX + o]) same = 0;
            }
    }
    check_ok(same, "dense forward: a row's bits do not depend on out_dim (4..%d)", OMAX);
    check_ok(worst < 2e-6f, "dense forward: out_dim 1..%d matches float64 (max err %.1e)", OMAX, worst);
}

/* Big enough for the matrix unit where there is one (src/sme.c), with sizes on
 * both sides of its 16- and 32-wide tiles and 256-deep blocks: forward and both
 * gradients against float64. The arrays sit one float off alignment and end in a
 * guard value. */
#define DR_GUARD 12345.0f

static float *guarded(size_t n) {
    float *v = malloc((n + 2) * sizeof(float));
    if (!v) abort();
    v[n + 1] = DR_GUARD;
    return v + 1;
}

static float worst_rel(const float *got, const double *want, size_t n, int *guard_ok) {
    double err = 0.0, size = 1e-30;
    for (size_t i = 0; i < n; i++) {
        err = fmax(err, fabs(got[i] - want[i]));
        size = fmax(size, fabs(want[i]));
    }
    *guard_ok &= got[n] == DR_GUARD;
    return (float)(err / size);
}

static void test_dense_batch_reference(void) {
    static const int shapes[][3] = {               /* n, out, in */
        { 8, 16, 128 }, { 9, 31, 65 }, { 16, 32, 256 }, { 17, 33, 257 }, { 31, 48, 64 },
        { 32, 49, 100 }, { 33, 64, 63 }, { 40, 70, 520 }, { 255, 16, 17 }, { 256, 17, 16 },
        { 257, 20, 15 }, { 300, 40, 21 }, { 1, 70, 519 }, { 3, 65, 255 }, { 33, 8, 1000 },
        { 300, 1, 200 }, { 64, 3, 512 }, { 20, 300, 40 }, { 1, 517, 523 }, { 1, 1029, 261 },
    };
    float worst = 0.0f;
    int guard_ok = 1;
    tk_rng rng = tk_rng_seed(131);
    for (size_t c = 0; c < sizeof shapes / sizeof *shapes; c++) {
        const int n = shapes[c][0], out = shapes[c][1], in = shapes[c][2];
        const int act = (int[]){ TK_ACT_IDENTITY, TK_ACT_RELU, TK_ACT_TANH }[c % 3];
        const size_t nw = (size_t)out * in, nx = (size_t)n * in, ny = (size_t)n * out;
        float *W = guarded(nw), *X = guarded(nx), *b = guarded(out), *G = guarded(ny);
        float *Z = guarded(ny), *Y = guarded(ny);
        float *dW = guarded(nw), *db = guarded(out), *dX = guarded(nx);
        double *z = calloc(ny, sizeof *z), *rw = calloc(nw, sizeof *rw);
        double *rb = calloc(out, sizeof *rb), *rx = calloc(nx, sizeof *rx);
        if (!z || !rw || !rb || !rx) abort();
        fill_rand(W, nw, &rng, 0.3f); fill_rand(X, nx, &rng, 1.0f);
        fill_rand(b, out, &rng, 1.0f); fill_rand(G, ny, &rng, 1.0f);

        tk_linear_forward_batch_f32(W, X, b, Z, Y, n, out, in, act);
        tk_linear_backward_batch_f32(W, X, Z, G, dW, db, dX, n, out, in, act);
        int act_ok = 1;
        for (int s = 0; s < n; s++)
            for (int o = 0; o < out; o++) {
                const size_t at = (size_t)s * out + o;
                z[at] = b[o];
                for (int i = 0; i < in; i++)
                    z[at] += (double)W[(size_t)o * in + i] * X[(size_t)s * in + i];
                act_ok &= Y[at] == tk_act_scalar(Z[at], act);
                const double dz = (double)G[at] * tk_act_grad_scalar(Z[at], act);
                rb[o] += dz;
                for (int i = 0; i < in; i++) {
                    rw[(size_t)o * in + i] += dz * X[(size_t)s * in + i];
                    rx[(size_t)s * in + i] += dz * W[(size_t)o * in + i];
                }
            }
        float e = worst_rel(Z, z, ny, &guard_ok);
        e = fmaxf(e, worst_rel(dW, rw, nw, &guard_ok));
        e = fmaxf(e, worst_rel(db, rb, out, &guard_ok));
        e = fmaxf(e, worst_rel(dX, rx, nx, &guard_ok));
        guard_ok &= Y[ny] == DR_GUARD;
        if (!act_ok) check_ok(0, "dense batch %dx%dx%d: Y is not act(Z)", n, out, in);
        worst = fmaxf(worst, e);
        float *const bufs[] = { W, X, b, G, Z, Y, dW, db, dX };
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i] - 1);
        free(z); free(rw); free(rb); free(rx);
    }
    check_ok(worst < 2e-6f, "dense batch: forward and gradients match float64 (max err %.1e)",
             worst);
    check_ok(guard_ok, "dense batch: nothing written past the end");
}

/* Stride-1 convolutions wide enough for the matrix unit, against float64. */
static void test_conv_batch_reference(void) {
    static const int shapes[][9] = {        /* n, in_c, in_h, in_w, out_c, kh, kw, pad, act */
        { 5, 6, 14, 14, 16, 5, 5, 0, TK_ACT_RELU },  { 9, 8, 9, 20, 17, 3, 3, 1, TK_ACT_TANH },
        { 8, 16, 7, 33, 32, 3, 3, 1, TK_ACT_RELU },  { 1, 17, 12, 16, 33, 3, 3, 2, TK_ACT_IDENTITY },
        { 3, 33, 6, 15, 40, 3, 3, 1, TK_ACT_RELU },  { 17, 7, 11, 13, 8, 3, 3, 0, TK_ACT_SIGMOID },
        { 2, 40, 10, 47, 70, 1, 1, 0, TK_ACT_RELU }, { 4, 3, 16, 18, 20, 5, 5, 2, TK_ACT_RELU },
        { 6, 12, 13, 17, 24, 2, 4, 1, TK_ACT_RELU }, { 10, 6, 8, 31, 15, 5, 5, 4, TK_ACT_TANH },
        { 9, 1, 19, 28, 6, 5, 5, 2, TK_ACT_RELU },   { 5, 3, 12, 19, 8, 3, 3, 1, TK_ACT_RELU },
        { 3, 16, 9, 21, 1, 3, 3, 1, TK_ACT_RELU },   { 2, 2, 5, 40, 3, 35, 35, 34, TK_ACT_RELU },
    };
    float worst = 0.0f;
    int guard_ok = 1, act_ok = 1, null_ok = 1;
    tk_rng rng = tk_rng_seed(173);
    for (size_t t = 0; t < sizeof shapes / sizeof *shapes; t++) {
        const int *q = shapes[t], n = q[0], ic = q[1], h = q[2], w = q[3], oc = q[4];
        const int kh = q[5], kw = q[6], pad = q[7], act = q[8];
        const int oh = h + 2 * pad - kh + 1, ow = w + 2 * pad - kw + 1;
        const size_t nx = (size_t)n * ic * h * w, ny = (size_t)n * oc * oh * ow;
        const size_t nk = (size_t)oc * ic * kh * kw;
        float *X = guarded(nx), *K = guarded(nk), *b = guarded(oc), *G = guarded(ny);
        float *Z = guarded(ny), *Y = guarded(ny), *Y2 = guarded(ny);
        float *dK = guarded(nk), *dK2 = guarded(nk), *db = guarded(oc), *dX = guarded(nx);
        double *z = calloc(ny, sizeof *z), *rk = calloc(nk, sizeof *rk);
        double *rb = calloc(oc, sizeof *rb), *rx = calloc(nx, sizeof *rx);
        if (!z || !rk || !rb || !rx) abort();
        fill_rand(X, nx, &rng, 1.0f); fill_rand(K, nk, &rng, 0.3f);
        fill_rand(b, oc, &rng, 1.0f); fill_rand(G, ny, &rng, 1.0f);

        tk_conv2d_forward_f32(X, K, b, Z, Y, n, ic, h, w, oc, kh, kw, 1, pad, act);
        tk_conv2d_predict_f32(X, K, b, Y2, n, ic, h, w, oc, kh, kw, 1, pad, act);
        tk_conv2d_backward_f32(X, K, Z, G, dK, db, dX, n, ic, h, w, oc, kh, kw, 1, pad, act);
        tk_conv2d_backward_f32(X, K, Z, G, dK2, db, NULL, n, ic, h, w, oc, kh, kw, 1, pad, act);
        null_ok &= !memcmp(Y, Y2, ny * sizeof *Y) && !memcmp(dK, dK2, nk * sizeof *dK);

        size_t at = 0;
        for (int s = 0; s < n; s++)
            for (int o = 0; o < oc; o++)
                for (int i = 0; i < oh; i++)
                    for (int j = 0; j < ow; j++, at++) {
                        const double dz = (double)G[at] * tk_act_grad_scalar(Z[at], act);
                        act_ok &= Y[at] == tk_act_scalar(Z[at], act);
                        z[at] = b[o];
                        rb[o] += dz;
                        for (int c = 0; c < ic; c++)
                            for (int y = 0; y < kh; y++)
                                for (int x = 0; x < kw; x++) {
                                    const int r = i + y - pad, u = j + x - pad;
                                    if (r < 0 || r >= h || u < 0 || u >= w) continue;
                                    const size_t kx = (((size_t)o * ic + c) * kh + y) * kw + x;
                                    const size_t xx = (((size_t)s * ic + c) * h + r) * w + u;
                                    z[at] += (double)K[kx] * X[xx];
                                    rk[kx] += dz * X[xx];
                                    rx[xx] += dz * K[kx];
                                }
                    }
        worst = fmaxf(worst, worst_rel(Z, z, ny, &guard_ok));
        worst = fmaxf(worst, worst_rel(dK, rk, nk, &guard_ok));
        worst = fmaxf(worst, worst_rel(db, rb, oc, &guard_ok));
        worst = fmaxf(worst, worst_rel(dX, rx, nx, &guard_ok));
        guard_ok &= Y[ny] == DR_GUARD && Y2[ny] == DR_GUARD && dK2[nk] == DR_GUARD;
        float *const bufs[] = { X, K, b, G, Z, Y, Y2, dK, dK2, db, dX };
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i] - 1);
        free(z); free(rk); free(rb); free(rx);
    }
    check_ok(worst < 4e-6f, "conv batch: forward and gradients match float64 (max err %.1e)",
             worst);
    check_ok(act_ok, "conv batch: Y is act(Z)");
    check_ok(null_ok, "conv batch: same result without Z and without dX");
    check_ok(guard_ok, "conv batch: nothing written past the end");
}

/* Every window/stride against a plain reference: values, first-maximum index,
 * argmax left out, a nan that must come through with its own index, and the same
 * gradient with and without the index. */
static void test_maxpool_reference(void) {
    enum { N = 3, C = 5, H = 13, W = 17, SZ = N * C * H * W };
    static float X[SZ], Y[SZ], Y2[SZ], dY[SZ], dX[SZ], dX2[SZ];
    static int32_t am[SZ];
    tk_rng rng = tk_rng_seed(61);
    int bad = 0;
    for (int pool = 1; pool <= 4; pool++)
        for (int stride = 1; stride <= 4; stride++)
            for (int with_nan = 0; with_nan < 2; with_nan++) {
                for (int i = 0; i < SZ; i++)      /* few levels: ties are common */
                    X[i] = floorf(tk_rng_f01(&rng) * 6.0f) - 3.0f;
                if (with_nan)
                    for (int i = 0; i < SZ; i += 29) X[i] = NAN;
                const int oh = tk_conv2d_out_dim(H, pool, stride, 0);
                const int ow = tk_conv2d_out_dim(W, pool, stride, 0);
                tk_maxpool2d_f32(X, Y, am, N, C, H, W, pool, stride);
                tk_maxpool2d_f32(X, Y2, NULL, N, C, H, W, pool, stride);
                for (int pl = 0; pl < N * C; pl++)
                    for (int q = 0; q < oh * ow; q++) {
                        const float *xp = X + pl * H * W;
                        const int at = q / ow * stride * W + q % ow * stride;
                        int best = at, seen = 0;
                        for (int k = 0; k < pool * pool && !seen; k++) {
                            const int i = at + k / pool * W + k % pool;
                            if (isnan(xp[i])) { best = i; seen = 1; }
                            else if (xp[i] > xp[best]) best = i;
                        }
                        const int o = pl * oh * ow + q;
                        if (am[o] != best || memcmp(&Y[o], &Y2[o], 4)
                            || (seen ? !isnan(Y[o]) : Y[o] != xp[best])) bad++;
                    }
                for (int i = 0; i < SZ; i++) dY[i] = tk_rng_f01(&rng) - 0.5f;
                tk_maxpool2d_backward_f32(dY, am, dX, N, C, H, W, oh, ow);
                tk_maxpool2d_grad_f32(X, dY, dX2, N, C, H, W, pool, stride);
                bad += memcmp(dX, dX2, sizeof dX) != 0;
            }
    check_ok(bad == 0, "maxpool: 16 window/stride pairs match the reference (%d wrong)", bad);
}

static void test_sgd_threaded(void) {
    enum { N = (1 << 19) + 5 };              /* past the threading threshold */
    float *W = malloc(N * sizeof *W), *dW = malloc(N * sizeof *dW), *R = malloc(N * sizeof *R);
    int bad = 0;
    if (W && dW && R) {
        for (int i = 0; i < N; i++) { W[i] = R[i] = 1.0f + (float)(i % 97); dW[i] = (float)(i % 13); }
        tk_sgd_update_f32(W, dW, N, 0.5f);
        for (int i = 0; i < N; i++) bad += W[i] != R[i] - 0.5f * dW[i];
    } else bad = -1;
    check_ok(bad == 0, "sgd over %d values: %d wrong", N, bad);
    free(W); free(dW); free(R);
}

/* Three steps against the formulas in float64; the long one is past the threading
 * threshold. */
static void test_momentum_and_adam(void) {
    static const int sizes[] = { 1, 7, 33, (1 << 19) + 5 };
    double worst_m = 0.0, worst_a = 0.0;
    for (size_t t = 0; t < sizeof sizes / sizeof *sizes; t++) {
        const int n = sizes[t];
        float *A = malloc(n * sizeof *A), *B = malloc(n * sizeof *B), *g = malloc(n * sizeof *g);
        float *v = calloc(n, sizeof *v), *m = calloc(n, sizeof *m), *s = calloc(n, sizeof *s);
        double *ref = calloc((size_t)n * 5, sizeof *ref);
        if (!A || !B || !g || !v || !m || !s || !ref) abort();
        double *a = ref, *b = ref + n, *rv = b + n, *rm = rv + n, *rs = rm + n;
        for (int i = 0; i < n; i++) a[i] = b[i] = A[i] = B[i] = (float)(i % 17) * 0.1f - 0.8f;
        for (int step = 1; step <= 3; step++) {
            for (int i = 0; i < n; i++) g[i] = (float)((i * step) % 13 - 6) * 0.25f;
            tk_momentum_update_f32(A, g, v, n, 0.1f, 0.9f);
            tk_adam_update_f32(B, g, m, s, n, step, 0.01, 0.9, 0.999, 1e-8);
            for (int i = 0; i < n; i++) {
                rv[i] = 0.9 * rv[i] + g[i];
                a[i] -= 0.1 * rv[i];
                rm[i] = 0.9 * rm[i] + 0.1 * g[i];
                rs[i] = 0.999 * rs[i] + 0.001 * g[i] * g[i];
                b[i] -= 0.01 * (rm[i] / (1 - pow(0.9, step)))
                      / (sqrt(rs[i] / (1 - pow(0.999, step))) + 1e-8);
                worst_m = fmax(worst_m, fabs(A[i] - a[i]));
                worst_a = fmax(worst_a, fabs(B[i] - b[i]));
            }
        }
        free(A); free(B); free(g); free(v); free(m); free(s); free(ref);
    }
    check_ok(worst_m < 1e-6, "momentum follows the formula (max error %.1e)", worst_m);
    check_ok(worst_a < 1e-6, "adam follows the paper (max error %.1e)", worst_a);
}

/* The bfloat16 averages: nearly the same path, also when the gradients shrink and the
 * averages have to fall. */
static void test_adam_bf16(void) {
    enum { N = (1 << 17) + 5, STEPS = 1500 };
    float *W = calloc(N, sizeof *W), *F = calloc(N, sizeof *F), *g = malloc(N * sizeof *g);
    float *m = calloc(N, sizeof *m), *s = calloc(N, sizeof *s);
    tk_bf16_t *hm = calloc(N, sizeof *hm), *hs = calloc(N, sizeof *hs);
    if (!W || !F || !g || !m || !s || !hm || !hs) abort();
    double apart = 0.0, moved = 0.0, ratio = 0.0;
    for (int step = 1; step <= STEPS; step++) {
        for (int i = 0; i < N; i++)
            g[i] = (step < 20 ? 1.0f : 0.05f) * (float)((i * 7 + step * 5) % 11 - 3);
        tk_adam_update_f32(F, g, m, s, N, step, 0.001, 0.9, 0.999, 1e-8);
        tk_adam_update_bf16(W, g, hm, hs, N, step, 0.001, 0.9, 0.999, 1e-8);
    }
    for (int i = 0; i < N; i++) {
        apart += pow((double)W[i] - F[i], 2);
        moved += pow(F[i], 2);
        ratio += tk_bf16_to_float(hs[i]) / s[i] / N;
    }
    apart = sqrt(apart / moved);
    check_ok(apart < 0.02 && fabs(ratio - 1.0) < 0.02,
             "adam with bf16 averages: W %.1e off, the squares %.4f of float", apart, ratio);
    free(W); free(F); free(g); free(m); free(s); free(hm); free(hs);
}

/* 128 input channels give 1152 taps, enough for dK to be split by taps on up to
 * twelve threads. The per-sample reference is a plain triple loop. */
static void test_conv_wide_dk(void) {
    enum { N = 3, IC = 128, OC = 7, H = 6, K = 3, KD = IC * K * K, P = 4 * 4 };
    const size_t xsz = N * IC * H * H, ysz = N * OC * P;
    float *X = malloc(xsz * 4), *dY = malloc(ysz * 4), *Z = calloc(ysz, 4);
    float *W = malloc(OC * KD * 4), *dK = malloc(OC * KD * 4), db[OC], worst = 0.0f;
    tk_rng rng = tk_rng_seed(83);
    fill_rand(X, xsz, &rng, 1.0f); fill_rand(dY, ysz, &rng, 1.0f); fill_rand(W, OC * KD, &rng, 1.0f);
    tk_conv2d_backward_f32(X, W, Z, dY, dK, db, NULL, N, IC, H, H, OC, K, K, 1, 0,
                           TK_ACT_IDENTITY);
    for (int o = 0; o < OC; o++)
        for (int t = 0; t < KD; t++) {
            double ref = 0;
            for (int s = 0; s < N; s++)
                for (int p = 0; p < P; p++)
                    ref += (double)dY[(s * OC + o) * P + p]
                         * X[((s * IC + t / 9) * H + p / 4 + t % 9 / 3) * H + p % 4 + t % 3];
            const float e = fabsf((float)ref - dK[o * KD + t]);
            if (e > worst) worst = e;
        }
    check_ok(worst < 1e-5f, "conv backward, 1152 taps: dK max error %.1e", worst);
    free(X); free(dY); free(Z); free(W); free(dK);
}

/* Stride 1 over every width from 5 to 24 at padding 0 to 3: the last columns of
 * a row can form a packed run shorter than the padding. */
static void test_conv_pad_width_sweep(int N, int IC, int OC) {
    enum { H = 7, WMAX = 24, KMAX = 5 };
    const size_t xmax = (size_t)N * IC * H * WMAX, kmax = (size_t)OC * IC * KMAX * KMAX;
    float *X = malloc(xmax * 4), *dX = malloc(xmax * 4), db[8];
    float *W = malloc(kmax * 4), *dK = malloc(kmax * 4);
    if (!X || !dX || !W || !dK || OC > 8) { check_ok(0, "pad sweep: alloc failed"); return; }
    tk_rng rng = tk_rng_seed(97);
    fill_rand(X, xmax, &rng, 1.0f);
    fill_rand(W, kmax, &rng, 1.0f);
    int bad = 0, shapes = 0;
    for (int k = 1; k <= KMAX; k += 2) for (int pad = 0; pad <= 3; pad++) for (int w = 5; w <= WMAX; w++) {
        const int oh = tk_conv2d_out_dim(H, k, 1, pad), ow = tk_conv2d_out_dim(w, k, 1, pad);
        const size_t ysz = (size_t)N * OC * oh * ow, ksz = (size_t)OC * IC * k * k, xsz = (size_t)N * IC * H * w;
        float *Y = malloc(ysz * 4), *Z = malloc(ysz * 4), *G = malloc(ysz * 4);
        double *rY = calloc(ysz, 8), *rK = calloc(ksz, 8), *rX = calloc(xsz, 8);
        if (!Y || !Z || !G || !rY || !rK || !rX) { check_ok(0, "pad sweep: alloc failed"); return; }
        fill_rand(G, ysz, &rng, 1.0f);
        for (int s = 0; s < N; s++) for (int o = 0; o < OC; o++)
        for (int y = 0; y < oh; y++) for (int x = 0; x < ow; x++) {
            const size_t yi = ((size_t)(s * OC + o) * oh + y) * ow + x;
            for (int c = 0; c < IC; c++) for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) {
                const int iy = y - pad + a, ix = x - pad + b;
                if (iy < 0 || iy >= H || ix < 0 || ix >= w) continue;
                const size_t ki = ((o * IC + c) * k + a) * k + b, xi = ((s * IC + c) * H + iy) * w + ix;
                rY[yi] += (double)W[ki] * X[xi];
                rK[ki] += (double)G[yi] * X[xi];
                rX[xi] += (double)G[yi] * W[ki];
            }
        }
        tk_conv2d_forward_f32(X, W, NULL, Z, Y, N, IC, H, w, OC, k, k, 1, pad, TK_ACT_IDENTITY);
        tk_conv2d_backward_f32(X, W, Z, G, dK, db, dX, N, IC, H, w, OC, k, k, 1, pad, TK_ACT_IDENTITY);
        int wrong = 0;
        for (size_t i = 0; i < ysz; i++) wrong += !(fabs(rY[i] - Y[i]) < 1e-4);
        for (size_t i = 0; i < ksz; i++) wrong += !(fabs(rK[i] - dK[i]) < 1e-3);
        for (size_t i = 0; i < xsz; i++) wrong += !(fabs(rX[i] - dX[i]) < 1e-4);
        bad += wrong != 0; shapes++;
        free(Y); free(Z); free(G); free(rY); free(rK); free(rX);
    }
    free(X); free(dX); free(W); free(dK);
    check_ok(bad == 0, "conv %dx%d->%d, pad 0-3 at widths 5-24: %d of %d shapes wrong",
             N, IC, OC, bad, shapes);
}

int main(void) {
    printf("Conv/pool/dense-batch gradient check (float32, central differences):\n");

    /* stride 1/2, pad 0/1/2, kh != kw, non-square inputs, three activations.
     * relu inputs get a bias nudge so no z sits on the z==0 kink (checked).
     * The lower block adds the degenerate shapes the three downstream CNN
     * consumers actually construct: single-channel edges, a 1x1 kernel with
     * padding (border outputs are bias-only), a whole-image kernel that
     * collapses to a 1x1 output, and stride > kernel with kh != kw. */
    const conv_cfg cfgs[] = {
        { 2, 2, 5, 6, 3, 3, 2, 1, 0, TK_ACT_TANH,     "s1 p0 3x2 tanh" },
        { 1, 1, 7, 5, 2, 3, 3, 2, 1, TK_ACT_IDENTITY, "s2 p1 3x3 ident" },
        { 2, 2, 6, 4, 2, 2, 3, 2, 2, TK_ACT_TANH,     "s2 p2 2x3 tanh" },
        { 2, 3, 4, 5, 4, 3, 3, 1, 1, TK_ACT_RELU,     "s1 p1 3x3 relu" },
        { 1, 2, 5, 5, 3, 1, 1, 1, 0, TK_ACT_TANH,     "s1 p0 1x1 tanh" },
        { 2, 1, 5, 5, 1, 3, 3, 1, 1, TK_ACT_TANH,     "in_c=1 out_c=1 s1 p1" },
        { 2, 3, 4, 4, 2, 1, 1, 1, 1, TK_ACT_IDENTITY, "1x1 kernel pad1 ident" },
        { 2, 2, 5, 5, 3, 5, 5, 1, 0, TK_ACT_TANH,     "output 1x1 (k==in)" },
        { 1, 2, 7, 6, 2, 3, 2, 3, 1, TK_ACT_TANH,     "s3 p1 3x2 kh!=kw" },
    };
    for (size_t i = 0; i < sizeof cfgs / sizeof *cfgs; i++) check_conv(&cfgs[i]);
    test_conv_vs_naive();
    test_conv_gemm_path_vs_naive();

    test_maxpool();

    check_linear_batch(TK_ACT_IDENTITY, "identity");
    check_linear_batch(TK_ACT_TANH,     "tanh");
    check_linear_batch(TK_ACT_RELU,     "relu");

    test_softmax_xent();
    test_sgd_update();
    test_sgd_update_list();
    test_upsample_adjoint();
    test_conv_training_reduces_loss();

    test_dense_leftover_rows();
    test_dense_batch_reference();
    test_conv_batch_reference();
    test_maxpool_reference();
    test_sgd_threaded();
    test_momentum_and_adam();
    test_adam_bf16();
    test_conv_wide_dk();
    test_conv_pad_width_sweep(2, 2, 3);
    test_conv_pad_width_sweep(40, 3, 3);          /* threaded: groups of samples */
    test_conv_pad_width_sweep(2, 2, 1);           /* one output channel */
    test_conv_pad_width_sweep(40, 3, 1);
    printf("\n%s\n", failures ? "FAILED" : "ALL PASSED");
    return failures ? 1 : 0;
}

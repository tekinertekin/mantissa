/* Conv benchmark: forward + backward throughput at LeNet-5 conv shapes
 * (LeCun et al., 1998, "Gradient-Based Learning Applied to Document
 * Recognition") and one VGG-style 3x3 block (Simonyan & Zisserman, 2014).
 * The conv family is pure float32 -- dtype-independent.
 *
 * The pool reads MANTISSA_THREADS once at creation, so serial vs threaded is
 * two runs of this binary (the `make benchconv` target does both):
 *   MANTISSA_THREADS=1 ./build/bench_conv    # serial
 *   ./build/bench_conv                       # all cores
 *
 * Timing uses CLOCK_MONOTONIC; a volatile sink keeps the work live. Numbers
 * are laptop-noisy -- run a few times. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/resource.h>
#include "conv.h"
#include "backprop.h"   /* tk_rng */
#include "pool.h"       /* tk_num_threads */

#define SAMPLES 5

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static volatile float g_sink = 0.0f;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median_of(double *v, int n) {
    qsort(v, n, sizeof *v, cmp_double);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* Process high-water RSS since start (see bench/benchmark.c for the platform
 * unit rationale: bytes on Darwin's ru_maxrss, kB on Linux's). Conv scratch
 * (im2col / packed panels) is allocated and freed per call, so this is the
 * one number that shows whether that churn ever pushes the process's peak
 * higher than the shape's own X/K/Y/dK/... buffers would need. */
static double peak_rss_mb(void) {
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u) != 0) return -1.0;
#if defined(__APPLE__)
    return (double)u.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)u.ru_maxrss / 1024.0;
#endif
}

typedef struct {
    const char *name;
    int n, in_c, in_h, in_w, out_c, kh, kw, stride, pad;
} shape;

static void bench_shape(const shape *sh, int reps) {
    const int oh = tk_conv2d_out_dim(sh->in_h, sh->kh, sh->stride, sh->pad);
    const int ow = tk_conv2d_out_dim(sh->in_w, sh->kw, sh->stride, sh->pad);
    const size_t xsz = (size_t)sh->n * sh->in_c * sh->in_h * sh->in_w;
    const size_t ksz = (size_t)sh->out_c * sh->in_c * sh->kh * sh->kw;
    const size_t ysz = (size_t)sh->n * sh->out_c * oh * ow;
    /* MACs per pass: one GEMM-equivalent forward; backward is two (dK + dX). */
    const double macs = (double)sh->n * sh->out_c * oh * ow
                      * sh->in_c * sh->kh * sh->kw;

    float *X = malloc(xsz * sizeof(float)), *K = malloc(ksz * sizeof(float));
    float *b = malloc((size_t)sh->out_c * sizeof(float));
    float *Z = malloc(ysz * sizeof(float)), *Y = malloc(ysz * sizeof(float));
    float *dY = malloc(ysz * sizeof(float));
    float *dK = malloc(ksz * sizeof(float));
    float *db = malloc((size_t)sh->out_c * sizeof(float));
    float *dX = malloc(xsz * sizeof(float));
    if (!X || !K || !b || !Z || !Y || !dY || !dK || !db || !dX) {
        printf("%s: alloc failed\n", sh->name);
        goto out;
    }
    tk_rng rng = tk_rng_seed(41);
    for (size_t i = 0; i < xsz; i++) X[i] = tk_rng_f01(&rng) - 0.5f;
    for (size_t i = 0; i < ksz; i++) K[i] = (tk_rng_f01(&rng) - 0.5f) * 0.5f;
    for (int i = 0; i < sh->out_c; i++) b[i] = 0.01f;
    for (size_t i = 0; i < ysz; i++) dY[i] = (tk_rng_f01(&rng) - 0.5f) * 0.1f;

    tk_conv2d_forward_f32(X, K, b, Z, Y, sh->n, sh->in_c, sh->in_h, sh->in_w,
                          sh->out_c, sh->kh, sh->kw, sh->stride, sh->pad,
                          TK_ACT_RELU);                            /* warm up */
    double fsamp[SAMPLES];
    for (int s = 0; s < SAMPLES; s++) {
        double t0 = now_s();
        for (int r = 0; r < reps; r++) {
            tk_conv2d_forward_f32(X, K, b, Z, Y, sh->n, sh->in_c, sh->in_h,
                                  sh->in_w, sh->out_c, sh->kh, sh->kw,
                                  sh->stride, sh->pad, TK_ACT_RELU);
            g_sink += Y[(size_t)r % ysz];
        }
        fsamp[s] = (now_s() - t0) / reps;
    }
    const double fdt = median_of(fsamp, SAMPLES);

    tk_conv2d_backward_f32(X, K, Z, dY, dK, db, dX, sh->n, sh->in_c,
                           sh->in_h, sh->in_w, sh->out_c, sh->kh, sh->kw,
                           sh->stride, sh->pad, TK_ACT_RELU);      /* warm up */
    double bsamp[SAMPLES];
    for (int s = 0; s < SAMPLES; s++) {
        double t0 = now_s();
        for (int r = 0; r < reps; r++) {
            tk_conv2d_backward_f32(X, K, Z, dY, dK, db, dX, sh->n, sh->in_c,
                                   sh->in_h, sh->in_w, sh->out_c, sh->kh, sh->kw,
                                   sh->stride, sh->pad, TK_ACT_RELU);
            g_sink += dK[(size_t)r % ksz];
        }
        bsamp[s] = (now_s() - t0) / reps;
    }
    const double bdt = median_of(bsamp, SAMPLES);

    printf("| %-26s | %3d | %8.3f | %7.2f | %8.3f | %7.2f |\n",
           sh->name, sh->n,
           fdt * 1e3, 2.0 * macs / fdt / 1e9,
           bdt * 1e3, 4.0 * macs / bdt / 1e9);
out:
    free(X); free(K); free(b); free(Z); free(Y);
    free(dY); free(dK); free(db); free(dX);
}

/* Median seconds per call over SAMPLES samples of `reps` calls. */
#define TIMED(out, reps, call) do {                                        \
        double samp_[SAMPLES];                                             \
        call;                                                /* warm up */ \
        for (int s_ = 0; s_ < SAMPLES; s_++) {                             \
            const double t0_ = now_s();                                    \
            for (int r_ = 0; r_ < (reps); r_++) { call; }                  \
            samp_[s_] = (now_s() - t0_) / (reps);                          \
        }                                                                  \
        (out) = median_of(samp_, SAMPLES);                                 \
    } while (0)

/* The batched float32 dense layer: conv nets' head and all of mantissa-mlp. */
static void bench_dense(const char *name, int n, int out, int in, int reps) {
    const size_t xsz = (size_t)n * in, ysz = (size_t)n * out, wsz = (size_t)out * in;
    float *W = malloc(wsz * 4), *dW = malloc(wsz * 4), *b = malloc((size_t)out * 4);
    float *X = malloc(xsz * 4), *dX = malloc(xsz * 4), *db = malloc((size_t)out * 4);
    float *Z = malloc(ysz * 4), *Y = malloc(ysz * 4), *dY = malloc(ysz * 4);
    if (!W || !dW || !b || !X || !dX || !db || !Z || !Y || !dY) {
        printf("%s: alloc failed\n", name); goto out;
    }
    tk_rng rng = tk_rng_seed(53);
    for (size_t i = 0; i < wsz; i++) W[i] = (tk_rng_f01(&rng) - 0.5f) * 0.1f;
    for (size_t i = 0; i < xsz; i++) X[i] = tk_rng_f01(&rng) - 0.5f;
    for (size_t i = 0; i < ysz; i++) dY[i] = (tk_rng_f01(&rng) - 0.5f) * 0.1f;
    for (int i = 0; i < out; i++) b[i] = 0.01f;
    const double macs = (double)n * out * in;
    double f, g;
    TIMED(f, reps, tk_linear_forward_batch_f32(W, X, b, Z, Y, n, out, in, TK_ACT_RELU));
    TIMED(g, reps, tk_linear_backward_batch_f32(W, X, Z, dY, dW, db, dX, n, out, in, TK_ACT_RELU));
    g_sink += Y[0] + dW[0];
    printf("| %-26s | %3d | %8.4f | %7.2f | %8.4f | %7.2f |\n",
           name, n, f * 1e3, 2.0 * macs / f / 1e9, g * 1e3, 4.0 * macs / g / 1e9);
out:
    free(W); free(dW); free(b); free(X); free(dX); free(db); free(Z); free(Y); free(dY);
}

/* Max pooling; the rate column is input elements per second. */
static void bench_pool(const char *name, int n, int c, int h, int pool, int stride, int reps) {
    const int oh = tk_conv2d_out_dim(h, pool, stride, 0);
    const size_t xsz = (size_t)n * c * h * h, ysz = (size_t)n * c * oh * oh;
    float *X = malloc(xsz * 4), *dX = malloc(xsz * 4), *Y = malloc(ysz * 4);
    int32_t *am = malloc(ysz * 4);
    if (!X || !dX || !Y || !am) { printf("%s: alloc failed\n", name); goto out; }
    tk_rng rng = tk_rng_seed(59);
    for (size_t i = 0; i < xsz; i++) X[i] = tk_rng_f01(&rng) - 0.5f;
    double f, g;
    TIMED(f, reps, tk_maxpool2d_f32(X, Y, am, n, c, h, h, pool, stride));
    TIMED(g, reps, tk_maxpool2d_backward_f32(Y, am, dX, n, c, h, h, pool, stride));
    g_sink += Y[0] + dX[0];
    printf("| %-26s | %3d | %8.4f | %7.2f | %8.4f | %7.2f |\n",
           name, n, f * 1e3, xsz / f / 1e9, g * 1e3, xsz / g / 1e9);
out:
    free(X); free(dX); free(Y); free(am);
}

int main(int argc, char **argv) {
    int reps = (argc > 1) ? atoi(argv[1]) : 50;
    if (reps <= 0) reps = 50;

    /* LeNet-5 conv layers (28x28 input variant) and one VGG 3x3 block. */
    const shape shapes[] = {
        { "LeNet C1 1x28x28->6@5x5",  32, 1, 28, 28,  6, 5, 5, 1, 0 },
        { "LeNet C3 6x14x14->16@5x5", 32, 6, 14, 14, 16, 5, 5, 1, 0 },
        { "VGG 3x32x32->64@3x3 p1",   16, 3, 32, 32, 64, 3, 3, 1, 1 },
        { "VGG 64x32x32->64@3x3 p1",  16, 64, 32, 32, 64, 3, 3, 1, 1 },
    };

    printf("=== mantissa conv benchmark  (float32 family, threads=%d, "
           "%d reps) ===\n", tk_num_threads(), reps);
    printf("note: single runs lie under DVFS -- reporting medians of %d samples, "
           "%d reps/sample\n", SAMPLES, reps);
    printf("| %-26s | bat | fwd ms   | GFLOP/s | bwd ms   | GFLOP/s |\n",
           "shape");
    printf("|----------------------------|-----|----------|---------|----------|---------|\n");
    for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++)
        bench_shape(&shapes[i], reps);

    printf("\n| %-26s | bat | fwd ms   | GFLOP/s | bwd ms   | GFLOP/s |\n", "dense");
    printf("|----------------------------|-----|----------|---------|----------|---------|\n");
    bench_dense("MLP hidden 784->64",     32,   64,  784, reps * 20);
    bench_dense("HIGGS MLP 28->300",      32,  300,   28, reps * 20);
    bench_dense("LeNet head 400->120",    32,  120,  400, reps * 20);
    bench_dense("autoencoder 784->256",   64,  256,  784, reps * 4);
    bench_dense("VGG head 4096->256",     32,  256, 4096, reps);

    printf("\n| %-26s | bat | fwd ms   | Gelem/s | bwd ms   | Gelem/s |\n", "max pooling");
    printf("|----------------------------|-----|----------|---------|----------|---------|\n");
    bench_pool("LeNet 6x24x24 2x2/2",     32,  6, 24, 2, 2, reps * 20);
    bench_pool("VGG 64x32x32 2x2/2",      16, 64, 32, 2, 2, reps);
    bench_pool("AlexNet 64x15x15 3x3/2",  32, 64, 15, 3, 2, reps);
    printf("\npeak RSS for the whole run: %.2f MB\n", peak_rss_mb());
    return 0;
}

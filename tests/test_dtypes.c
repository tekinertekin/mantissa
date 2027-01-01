#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include "dtypes.h"
#include "ops.h"
#include "backprop.h"   /* tk_rng, tk_sgd_step (SR unbiasedness test) */

static int failures = 0;

static void check_ok(int ok, const char *fmt, ...) {
    va_list ap;
    if (!ok) failures++;
    printf("  [%s] ", ok ? "OK" : "!!");
    va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
    printf("\n");
}

/* Relative tolerance: a K-mantissa-bit format can only pin a value to ~2^-K of
 * its magnitude, so a fixed absolute bound is the wrong test for large values
 * (e.g. tekin8's step near 100 is 8). `floor` covers values near zero. */
static void check(const char *name, float got, float want, float rel, float floor) {
    float err = fabsf(got - want);
    float tol = rel * fabsf(want) + floor;
    check_ok(err <= tol, "%-22s got=%.6g want=%.6g err=%.3g", name, got, want, err);
}

static void test_roundtrips(void) {
    /* Round-trip a few values through every format. Tolerances reflect each
     * format's precision, so this doubles as a spec check. */
    float xs[] = { 0.0f, 1.0f, -2.75f, 0.5f, 3.14159f, 100.0f, 0.01f };
    int   n    = (int)(sizeof(xs) / sizeof(xs[0]));

    printf("float32 round-trip (exact):\n");
    for (int i = 0; i < n; i++) check("f32", xs[i], xs[i], 0.0f, 0.0f);

    printf("fp16 round-trip (10-bit mantissa, rel ~2^-11):\n");
    for (int i = 0; i < n; i++)
        check("fp16", tk_fp16_to_float(tk_float_to_fp16(xs[i])), xs[i], 5e-4f, 1e-4f);

    printf("bfloat16 round-trip (7-bit mantissa, rel ~2^-8):\n");
    for (int i = 0; i < n; i++)
        check("bf16", tk_bf16_to_float(tk_float_to_bf16(xs[i])), xs[i], 4e-3f, 1e-4f);

    printf("tekin32 round-trip (24-bit mantissa, near-exact):\n");
    for (int i = 0; i < n; i++)
        check("t32", tk_t32_to_float(tk_float_to_t32(xs[i])), xs[i], 1e-6f, 1e-7f);

    printf("tekin8 (E4M3) round-trip (3-bit mantissa, rel ~2^-4):\n");
    for (int i = 0; i < n; i++)
        check("t8", tk_f8_to_float(tk_float_to_f8(xs[i])), xs[i], 0.07f, 1e-3f);

    printf("fp8_e5m2 round-trip (2-bit mantissa, wider range):\n");
    for (int i = 0; i < n; i++)
        check("e5m2", tk_e5m2_to_float(tk_float_to_e5m2(xs[i])), xs[i], 0.15f, 1e-3f);

    printf("fp4 (E2M1) round-trip on its exact grid {0,.5,1,1.5,2,3,4,6}:\n");
    float g[] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    for (int i = 0; i < (int)(sizeof(g) / sizeof(g[0])); i++)
        check("fp4", tk_fp4_to_float(tk_float_to_fp4(g[i])), g[i], 0.0f, 0.0f);
}

static void test_and_perceptron(void) {
    /* A 2-input AND perceptron built from the generic dense-layer primitive. */
    printf("\nAND perceptron via tk_linear_forward (step):\n");
    tk_scalar_t W[2]   = { TK_FROM_FLOAT(1.0f), TK_FROM_FLOAT(1.0f) };
    tk_scalar_t b[1]   = { TK_FROM_FLOAT(-1.5f) };
    float want[4]      = { 0, 0, 0, 1 };
    float in[4][2]     = { {0,0}, {0,1}, {1,0}, {1,1} };
    for (int i = 0; i < 4; i++) {
        tk_scalar_t x[2] = { TK_FROM_FLOAT(in[i][0]), TK_FROM_FLOAT(in[i][1]) };
        float y;
        tk_linear_forward(W, x, b, &y, 1, 2, TK_ACT_STEP);
        char lbl[16]; snprintf(lbl, sizeof lbl, "AND(%d,%d)", (int)in[i][0], (int)in[i][1]);
        check(lbl, y, want[i], 0.0f, 0.0f);
    }
}

static void test_simd_kernel(void) {
    /* Exercise the register-blocked SIMD kernel (out>=4, in>=8 hits tk__dot4's
     * 4-row NEON/AVX2 path) against a scalar reference. This is what validates
     * the vectorized kernels — e.g. the AVX2 path when CI runs on x86. I=44
     * covers every sub-loop of the two-chain AVX2 kernel: the 16-wide main loop
     * twice (chain accumulation across iterations), the 8-wide residual, and
     * the scalar tail — so a bug in any of the three is caught on real x86. */
    printf("\nlinear layer vs scalar reference (SIMD kernel check):\n");
    enum { O = 8, I = 44 };
    tk_scalar_t Wl[O * I], xl[I], bl[O];
    for (int k = 0; k < O * I; k++) Wl[k] = TK_FROM_FLOAT(((k % 9) - 4) * 0.1f);
    for (int k = 0; k < I; k++)     xl[k] = TK_FROM_FLOAT(((k % 5) - 2) * 0.2f);
    for (int k = 0; k < O; k++)     bl[k] = TK_FROM_FLOAT(0.05f);
    float y[O];
    tk_linear_forward(Wl, xl, bl, y, O, I, TK_ACT_RELU);
    for (int o = 0; o < O; o++) {
        float z = TK_TO_FLOAT(bl[o]);
        for (int i = 0; i < I; i++) z += TK_TO_FLOAT(Wl[o * I + i]) * TK_TO_FLOAT(xl[i]);
        float ref = z > 0.0f ? z : 0.0f;               /* relu */
        char lbl[16]; snprintf(lbl, sizeof lbl, "row%d", o);
        check(lbl, y[o], ref, 1e-4f, 1e-4f);           /* differ only by reduction order */
    }
}

static void test_nonfinite(void) {
    /* Non-finite handling. bf16/fp16/tekin32/e5m2 encode and preserve NaN/Inf;
     * tekin8 (E4M3) and fp4 have no Inf and clamp to their max finite (480, 6)
     * by design — see docs/DESIGN.md. */
    printf("\nnon-finite conversions:\n");
    check_ok(isnan(tk_fp16_to_float(tk_float_to_fp16(NAN)))
          && isinf(tk_fp16_to_float(tk_float_to_fp16(INFINITY)))
          && isinf(tk_fp16_to_float(tk_float_to_fp16(1e6f)))     /* >= 65520 -> inf */
          && tk_fp16_to_float(tk_float_to_fp16(-INFINITY)) < 0.0f,
          "fp16 nan/inf preserved, overflow -> inf");

    check_ok(isnan(tk_bf16_to_float(tk_float_to_bf16(NAN)))
          && isinf(tk_bf16_to_float(tk_float_to_bf16(INFINITY))),
          "bf16 nan/inf preserved");

    check_ok(isnan(tk_t32_to_float(tk_float_to_t32(NAN)))
          && isinf(tk_t32_to_float(tk_float_to_t32(INFINITY))),
          "tekin32 nan/inf preserved");

    check_ok(isnan(tk_e5m2_to_float(tk_float_to_e5m2(NAN)))
          && isinf(tk_e5m2_to_float(tk_float_to_e5m2(INFINITY)))
          && isinf(tk_e5m2_to_float(tk_float_to_e5m2(1e6f))),    /* >= 61440 -> inf */
          "e5m2 nan/inf preserved, overflow -> inf");

    check_ok(fabsf(tk_f8_to_float(tk_float_to_f8(NAN)))      == 480.0f
          && tk_f8_to_float(tk_float_to_f8(INFINITY))        == 480.0f
          && tk_f8_to_float(tk_float_to_f8(-INFINITY))       == -480.0f
          && tk_f8_to_float(tk_float_to_f8(1e6f))            == 480.0f,
          "tekin8 clamps non-finite/overflow to +-480");

    check_ok(fabsf(tk_fp4_to_float(tk_float_to_fp4(NAN)))    == 6.0f
          && tk_fp4_to_float(tk_float_to_fp4(INFINITY))      == 6.0f
          && tk_fp4_to_float(tk_float_to_fp4(-INFINITY))     == -6.0f
          && tk_fp4_to_float(tk_float_to_fp4(100.0f))        == 6.0f
          && tk_fp4_to_float(tk_float_to_fp4(1e9f))          == 6.0f
          && tk_fp4_to_float(tk_float_to_fp4(-1e30f))        == -6.0f,
          "fp4 clamps non-finite/overflow to +-6");
}

static void test_forward_f32(void) {
    /* tk_linear_forward_f32 — the FFI entry point every language binding uses —
     * against a quantize-then-accumulate scalar reference. */
    printf("\ntk_linear_forward_f32 vs scalar reference:\n");
    enum { O = 5, I = 7 };
    float Wf[O * I], xf[I], bf[O], y[O];
    for (int k = 0; k < O * I; k++) Wf[k] = ((k % 9) - 4) * 0.11f;
    for (int k = 0; k < I; k++)     xf[k] = ((k % 5) - 2) * 0.21f;
    for (int k = 0; k < O; k++)     bf[k] = 0.05f * (float)(k - 2);
    tk_linear_forward_f32(Wf, xf, bf, y, O, I, TK_ACT_TANH);
    for (int o = 0; o < O; o++) {
        float z = TK_TO_FLOAT(TK_FROM_FLOAT(bf[o]));
        for (int i = 0; i < I; i++)
            z += TK_TO_FLOAT(TK_FROM_FLOAT(Wf[o * I + i])) *
                 TK_TO_FLOAT(TK_FROM_FLOAT(xf[i]));
        char lbl[16]; snprintf(lbl, sizeof lbl, "f32 row%d", o);
        check(lbl, y[o], tk_act_scalar(z, TK_ACT_TANH), 1e-4f, 1e-5f);
    }
}

static void test_threaded_layer(void) {
    /* Above the multithread threshold (out*in >= TK_MT_MIN_WORK) rows are split
     * across the pool; every row must still match a scalar reference to
     * reduction-order noise. Note: which kernel computes a row (4-row SIMD
     * block vs the scalar chunk-leftover) shifts with chunk boundaries, i.e.
     * with thread count — so results are reproducible only to ~ULP across
     * MANTISSA_THREADS settings, which is why this check is tolerance-based. */
    printf("\n600x600 layer vs scalar reference (threaded path):\n");
    enum { O = 600, I = 600 };
    tk_scalar_t *Wl = malloc(sizeof(tk_scalar_t) * O * I);
    tk_scalar_t *xl = malloc(sizeof(tk_scalar_t) * I);
    float       *y  = malloc(sizeof(float) * O);
    if (Wl && xl && y) {
        tk_rng r = tk_rng_seed(123);
        for (int k = 0; k < O * I; k++) Wl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
        for (int k = 0; k < I; k++)     xl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
        tk_linear_forward(Wl, xl, NULL, y, O, I, TK_ACT_IDENTITY);
        float max_abs = 0.0f;
        for (int o = 0; o < O; o++) {
            float z = 0.0f;
            for (int i = 0; i < I; i++)
                z += TK_TO_FLOAT(Wl[(size_t)o * I + i]) * TK_TO_FLOAT(xl[i]);
            float d = fabsf(y[o] - z);
            if (d > max_abs) max_abs = d;
        }
        check_ok(max_abs < 5e-3f, "max |threaded+simd - scalar| = %.2e", max_abs);
    }
    free(Wl); free(xl); free(y);
}

/* One sample of a layer large enough for the matrix unit, odd in both directions, against
 * float64. The rows end at the end of the buffer, where a sanitizer would see a step out. */
static void test_large_forward(void) {
    enum { O = 517, I = 523 };
    tk_scalar_t *W = malloc(sizeof(tk_scalar_t) * O * I), *x = malloc(sizeof(tk_scalar_t) * I);
    tk_scalar_t b[O];
    float *y = malloc(sizeof(float) * (O + 1));
    if (!W || !x || !y) abort();
    tk_rng r = tk_rng_seed(516);
    for (int k = 0; k < O * I; k++) W[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    for (int k = 0; k < I; k++) x[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    for (int k = 0; k < O; k++) b[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    y[O] = 123.0f;
    tk_linear_forward(W, x, b, y, O, I, TK_ACT_IDENTITY);
    double worst = 0;
    for (int o = 0; o < O; o++) {
        double z = TK_TO_FLOAT(b[o]), size = fabs(z);
        for (int i = 0; i < I; i++) {
            const double p = (double)TK_TO_FLOAT(W[o * I + i]) * TK_TO_FLOAT(x[i]);
            z += p; size += fabs(p);
        }
        worst = fmax(worst, fabs(y[o] - z) / size);
    }
    check_ok(worst < 1e-6 && y[O] == 123.0f, "a %dx%d layer matches float64 (error %.1e of the sum)",
             O, I, worst);
    free(W); free(x); free(y);
}

static void test_batch_forward(void) {
    /* Batch forward must match per-sample tk_linear_forward to reduction-order
     * noise (same kernel; only chunk boundaries can shift kernel selection). */
    printf("\ntk_linear_forward_batch vs per-sample:\n");
    enum { NS = 5, O = 600, I = 600 };
    tk_scalar_t *Wl = malloc(sizeof(tk_scalar_t) * O * I);
    tk_scalar_t *Xl = malloc(sizeof(tk_scalar_t) * NS * I);
    float *Yb = malloc(sizeof(float) * NS * O), *ys = malloc(sizeof(float) * O);
    if (Wl && Xl && Yb && ys) {
        tk_rng r = tk_rng_seed(77);
        for (int k = 0; k < O * I; k++)  Wl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
        for (int k = 0; k < NS * I; k++) Xl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
        tk_linear_forward_batch(Wl, Xl, NULL, Yb, NS, O, I, TK_ACT_TANH);
        float max_abs = 0.0f;
        for (int s = 0; s < NS; s++) {
            tk_linear_forward(Wl, Xl + (size_t)s * I, NULL, ys, O, I, TK_ACT_TANH);
            for (int o = 0; o < O; o++) {
                float d = fabsf(Yb[(size_t)s * O + o] - ys[o]);
                if (d > max_abs) max_abs = d;
            }
        }
        check_ok(max_abs < 5e-3f, "max |batch - per-sample| = %.2e", max_abs);
    }
    free(Wl); free(Xl); free(Yb); free(ys);
}

static void test_sr_unbiased(void) {
    /* Stochastic rounding is unbiased (Gupta et al., 2015): the mean of many
     * independent SR write-backs equals the true value, not the nearest grid
     * point. w = ±1.0 (exact in every format), one SGD step to ±1.2; the
     * negative mirror exercises SR's sign-magnitude rounding direction. */
    printf("\nstochastic rounding unbiasedness (+/-1.0 -> +/-1.2):\n");
    enum { TRIALS = 40000 };
    tk_optim opt = { 1.0f, 0.0f, 0.0f, 1 };
    tk_rng r = tk_rng_seed(2024);
    for (int sign = 1; sign >= -1; sign -= 2) {
        double acc = 0.0;
        for (int k = 0; k < TRIALS; k++) {
            tk_scalar_t w = TK_FROM_FLOAT(sign * 1.0f);
            float g = sign * -0.2f;
            tk_sgd_step(&w, &g, 1, &opt, &r);
            acc += (double)TK_TO_FLOAT(w);
        }
        check(sign > 0 ? "SR mean of 40k" : "SR mean of 40k (neg)",
              (float)(acc / TRIALS), sign * 1.2f, 0.0f, 5e-3f);
    }
}

/* test_sr_unbiased above only probes |w| >= 1.0, which is target-NORMAL in every
 * format -- the band where SR's float32-lattice construction is valid. Below the
 * format's smallest normal the representable grid turns uniform, and getting
 * that wrong is invisible to the test above: it made fp4's E[SR(0.75)] come out
 * 0.5 instead of 0.75, and collapsed every fp4 |v| <= 0.25 to exactly 0. These
 * two tests pin the low band, where fp4 (smallest normal 1.0) lives almost
 * entirely and where SR matters most, since that is the regime it exists for. */
static void test_sr_unbiased_subnormal(void) {
    printf("\nSR unbiasedness below the smallest normal (1.0 -> 0.9375):\n");
    enum { TRIALS = 200000 };
    tk_optim opt = { 1.0f, 0.0f, 0.0f, 1 };
    tk_rng r = tk_rng_seed(2024);
    double acc = 0.0;
    for (int k = 0; k < TRIALS; k++) {
        tk_scalar_t w = TK_FROM_FLOAT(1.0f);
        float g = 0.0625f;                      /* w - lr*g = 0.9375 exactly */
        tk_sgd_step(&w, &g, 1, &opt, &r);
        acc += (double)TK_TO_FLOAT(w);
    }
    /* Bound from the estimator, not from what happens to pass: the write-back is
     * Bernoulli on a grid of step s, so the mean's standard error is at most
     * s/(2*sqrt(TRIALS)). fp4 has the coarsest grid here (s = 0.5), giving
     * ~5.6e-4; 4e-3 is ~7 SE, loose enough never to flake and still ~16x tighter
     * than the 6.3e-2 bias the pre-fix code showed. */
    check("SR mean of 200k (0.9375)", (float)(acc / TRIALS), 0.9375f, 0.0f, 4e-3f);
}

/* The test above is anchored at 0.9375, which is subnormal only for fp4 (whose
 * smallest normal is 1.0). Every other narrow format keeps its subnormal band far
 * lower -- 2^-6 for tekin8, 2^-14 for e5m2/fp16 -- so that test cannot see a bug
 * there. This one is expressed in units of the format's OWN grid step: w starts
 * at two steps (exactly representable, m=2) and one SGD step lands it on 1.5
 * steps, which is never representable, so SR must split evenly between m=1 and
 * m=2 and average back to 1.5 steps. Pre-fix, tekin8 returned two steps instead
 * of 1.5 -- the fast path put its `down` candidate off the uniform grid and the
 * closing conversion re-rounded it after the coin had been flipped. */
#if TK_MANT_BITS < 23 && TK_SUB_SHIFT <= 30
static void test_sr_unbiased_own_subnormal(void) {
    printf("\nSR unbiasedness inside this format's own subnormal band:\n");
    enum { TRIALS = 200000 };
    const float step = ldexpf(1.0f, -TK_SUB_SHIFT);
    tk_optim opt = { 1.0f, 0.0f, 0.0f, 1 };
    tk_rng r = tk_rng_seed(31337);
    double acc = 0.0;
    for (int k = 0; k < TRIALS; k++) {
        tk_scalar_t w = TK_FROM_FLOAT(2.0f * step);
        float g = 0.5f * step;
        tk_sgd_step(&w, &g, 1, &opt, &r);
        acc += (double)TK_TO_FLOAT(w);
    }
    /* Same estimator bound as above, in grid units: SE <= step/(2*sqrt(TRIALS))
     * ~= 1.1e-3 steps, so 0.02 steps is ~18 SE and cannot flake, while the
     * pre-fix error was a full 0.5 steps -- 25x larger. */
    check("SR mean of 200k (1.5 steps)", (float)(acc / TRIALS), 1.5f * step,
          0.0f, 0.02f * step);
}
#endif

/* The tests above step one weight at a time; this one steps a long array, over several
 * blocks and in every position of a vector. Each result must be a neighbour of the
 * exact value, the mean over the array must be the value, the same seed must give the
 * same weights, and nan and inf must stay where they are. */
static void test_sr_array(void) {
    printf("\nSR over an array:\n");
    enum { N = 300007 };
    static tk_scalar_t W[N], again[N];
    static float g[N];
    const tk_optim opt = { 1.0f, 0.0f, 0.0f, 1 };
    const float targets[] = { 1.2f, -2.9f, 0.7f, 0.3f };
    for (size_t t = 0; t < sizeof targets / sizeof *targets; t++) {
        const float v = targets[t];
        for (int i = 0; i < N; i++) { W[i] = again[i] = TK_FROM_FLOAT(0.0f); g[i] = -v; }
        g[5] = NAN; g[N - 1] = -INFINITY;
        tk_rng r = tk_rng_seed(7), r2 = tk_rng_seed(7);
        tk_sgd_step(W, g, N, &opt, &r);
        tk_sgd_step(again, g, N, &opt, &r2);
        float lo = INFINITY, hi = -INFINITY;
        double sum = 0;
        for (int i = 0; i < N - 1; i++) {
            if (i == 5) continue;
            const float w = TK_TO_FLOAT(W[i]);
            sum += w;
            if (w < lo) lo = w;
            if (w > hi) hi = w;
        }
        /* neighbours: nothing of the format lies strictly between them */
        const float mid = TK_TO_FLOAT(TK_FROM_FLOAT(0.5f * (lo + hi)));
        const double se = (double)(hi - lo) / (2 * sqrt(N));
        check_ok(lo <= v && v <= hi && (mid == lo || mid == hi)
              && fabs(sum / (N - 2) - v) <= 6 * se + 1e-6 && !memcmp(W, again, sizeof W),
                 "%g: between %g and %g, mean %.5f", v, lo, hi, sum / (N - 2));
        /* a nan has no sign to rely on, and formats without one store something else */
        const tk_scalar_t nan = TK_FROM_FLOAT(NAN), neg = TK_FROM_FLOAT(-NAN);
        const int nan_ok = isnan(TK_TO_FLOAT(W[5])) || !memcmp(&W[5], &nan, sizeof nan)
                                                    || !memcmp(&W[5], &neg, sizeof neg);
        check_ok(nan_ok && TK_TO_FLOAT(W[N - 1]) == TK_TO_FLOAT(TK_FROM_FLOAT(INFINITY)),
                 "nan and inf are stored as TK_FROM_FLOAT stores them");
    }
}

static void test_sr_accumulates(void) {
    /* config.h's claim for SR: an update too small to change the stored value
     * still accumulates in expectation, which is what lets a narrow type train
     * without an fp32 master copy. Round-to-nearest provably stalls; SR must not.
     * Uses a step of an eighth of the format's ULP, repeated 50 times. */
    printf("\nSR: sub-ULP updates accumulate where round-to-nearest stalls:\n");
#if TK_MANT_BITS > 20
    /* Not applicable to the float32-class formats. The probe needs w - lr*g to
     * still carry delta = 2^-(TK_MANT_BITS+3) when computed in float32, but the
     * spacing just below 1.0 is 2^-24, so delta survives only while
     * TK_MANT_BITS <= 21. Above that the update is lost to the ambient float
     * arithmetic before the storage grid is ever consulted -- and SR is a no-op
     * for these formats anyway (their grid is exact, see tk_sr_from_float's
     * TK_MANT_BITS >= 23 branch), so there is nothing here to test. */
    check_ok(1, "not applicable: TK_MANT_BITS=%d is float32-class, SR grid exact",
             TK_MANT_BITS);
#else
    const float ulp   = ldexpf(1.0f, -TK_MANT_BITS);
    const float delta = ulp / 8.0f;
    enum { STEPS = 50, TRIALS = 20000 };
    tk_optim rtn = { 1.0f, 0.0f, 0.0f, 0 }, sr = { 1.0f, 0.0f, 0.0f, 1 };

    tk_scalar_t w = TK_FROM_FLOAT(1.0f);
    float g = delta;
    for (int s = 0; s < STEPS; s++) tk_sgd_step(&w, &g, 1, &rtn, NULL);
    check_ok(TK_TO_FLOAT(w) == 1.0f,
             "round-to-nearest stalls after %d sub-ULP/8 steps (w=%.9g)",
             STEPS, TK_TO_FLOAT(w));

    tk_rng r = tk_rng_seed(2718);
    double acc = 0.0;
    for (int t = 0; t < TRIALS; t++) {
        tk_scalar_t wt = TK_FROM_FLOAT(1.0f);
        float gt = delta;
        for (int s = 0; s < STEPS; s++) tk_sgd_step(&wt, &gt, 1, &sr, &r);
        acc += (double)TK_TO_FLOAT(wt);
    }
    /* 50 steps of ulp/8 is 6.25 ULP of drift; allow a twentieth of a ULP, which
     * is well above the estimator's noise and far below the drift being checked. */
    check("SR mean after 50 steps", (float)(acc / TRIALS),
          1.0f - STEPS * delta, 0.0f, 0.05f * ulp);
#endif
}

/* ---- exact bit-pattern round-trips at format edges ------------------------
 * For every narrow format, encode(decode(p)) must reproduce p exactly for any
 * bit pattern p that is itself a valid "canonical" encoding: zero/signed
 * zero, smallest/largest subnormal, the subnormal/normal boundary, and max
 * finite. This is a stronger check than test_roundtrips' round-trip-through-
 * decimal above: it pins the WRITE path's fidelity on values the format
 * ALREADY represents, with no source of error except the encoder itself.
 * Verified by direct probe against dtypes.c before writing this: every case
 * below round-trips bit-exact. NaN patterns are excluded (the encoders
 * canonicalize to a fixed quiet NaN -- see test_nan_canonicalization), which
 * is documented, not a round-trip bug. */
static void test_edge_bitpatterns(void) {
    printf("\nexact edge bit-pattern round-trips (encode(decode(p)) == p):\n");
    int ok = 1;

    /* fp16: +-0, +-smallest subnormal, +-largest subnormal, smallest normal,
     * max finite (65504). */
    uint16_t fp16_p[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x7BFF };
    for (unsigned i = 0; i < sizeof(fp16_p) / sizeof(*fp16_p); i++) {
        tk_fp16_t p2 = tk_float_to_fp16(tk_fp16_to_float(fp16_p[i]));
        if (p2 != fp16_p[i]) { ok = 0; check_ok(0, "fp16 0x%04x -> 0x%04x", fp16_p[i], p2); }
    }

    /* e5m2: same edge shape, its own subnormal/max-finite values. */
    uint8_t e5m2_p[] = { 0x00, 0x80, 0x01, 0x81, 0x03, 0x83, 0x04, 0x7B };
    for (unsigned i = 0; i < sizeof(e5m2_p) / sizeof(*e5m2_p); i++) {
        tk_e5m2_t p2 = tk_float_to_e5m2(tk_e5m2_to_float(e5m2_p[i]));
        if (p2 != e5m2_p[i]) { ok = 0; check_ok(0, "e5m2 0x%02x -> 0x%02x", e5m2_p[i], p2); }
    }

    /* tekin8 (E4M3): same shape, no inf slot. */
    uint8_t f8_p[] = { 0x00, 0x80, 0x01, 0x81, 0x07, 0x87, 0x08, 0x77 };
    for (unsigned i = 0; i < sizeof(f8_p) / sizeof(*f8_p); i++) {
        tk_f8_t p2 = tk_float_to_f8(tk_f8_to_float(f8_p[i]));
        if (p2 != f8_p[i]) { ok = 0; check_ok(0, "tekin8 0x%02x -> 0x%02x", f8_p[i], p2); }
    }

    /* tekin32: +-0, +-smallest/largest subnormal, smallest normal, +-inf. */
    uint32_t t32_p[] = { 0x00000000, 0x80000000, 0x00000001, 0x80000001,
                          0x00FFFFFF, 0x80FFFFFF, 0x01000000, 0x7F000000, 0xFF000000 };
    for (unsigned i = 0; i < sizeof(t32_p) / sizeof(*t32_p); i++) {
        tk_t32_t p2 = tk_float_to_t32(tk_t32_to_float(t32_p[i]));
        if (p2 != t32_p[i]) { ok = 0; check_ok(0, "tekin32 0x%08x -> 0x%08x", t32_p[i], p2); }
    }

    /* bf16: every 16-bit pattern is exactly one float32 (top 16 bits, low 16
     * zero), so any non-NaN pattern must round-trip exactly. */
    uint16_t bf16_p[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80 };
    for (unsigned i = 0; i < sizeof(bf16_p) / sizeof(*bf16_p); i++) {
        tk_bf16_t p2 = tk_float_to_bf16(tk_bf16_to_float(bf16_p[i]));
        if (p2 != bf16_p[i]) { ok = 0; check_ok(0, "bf16 0x%04x -> 0x%04x", bf16_p[i], p2); }
    }

    check_ok(ok, "fp16/e5m2/tekin8/tekin32/bf16 edge patterns round-trip exactly "
             "(zero, signed zero, min/max subnormal, subnormal/normal boundary)");
}

/* The 8-bit and 4-bit formats are small enough to sweep whole, so no pattern
 * can be unreachable from the write path. tekin8's top binade (256..448) was:
 * the encoder saturated from 248 up, and the edge list above stopped at 240. */
static void test_all_narrow_patterns(void) {
    printf("\nevery 8-bit and 4-bit pattern round-trips:\n");
    int bad8 = 0, bade = 0, bad4 = 0;
    for (int p = 0; p < 256; p++) {
        if (tk_float_to_f8(tk_f8_to_float((tk_f8_t)p)) != p) bad8++;
        const float e = tk_e5m2_to_float((tk_e5m2_t)p);
        if (!isnan(e) && tk_float_to_e5m2(e) != p) bade++;
    }
    for (int p = 0; p < 16; p++)
        if (tk_float_to_fp4(tk_fp4_to_float((tk_fp4_t)p)) != p) bad4++;
    check_ok(bad8 == 0, "tekin8: %d of 256 patterns unreachable", bad8);
    check_ok(bade == 0, "e5m2: %d non-NaN patterns unreachable", bade);
    check_ok(bad4 == 0, "fp4: %d of 16 patterns unreachable", bad4);
    check_ok(tk_f8_to_float(tk_float_to_f8(255.0f)) == 256.0f
          && tk_f8_to_float(tk_float_to_f8(463.9f)) == 448.0f
          && tk_f8_to_float(tk_float_to_f8(464.0f)) == 480.0f,
             "tekin8 saturates at 464, the midpoint below 480");
}

/* The blocked path scales every block's peak towards TK_MAX_MAG, so it lives in
 * the top binades that ordinary weights never reach. Compare it with float32. */
static void test_blocked_accuracy(void) {
    printf("\nblock-scaled forward vs float32:\n");
    enum { O = 6, I = 128, NB = (I + TK_BLOCK - 1) / TK_BLOCK };
    static float W[O * I], x[I]; float y[O];
    static tk_scalar_t Wq[O * I], xq[I]; uint8_t ws[O * NB], xs[NB];
    tk_rng r = tk_rng_seed(0x5EED5EED5EEDull);
    for (int i = 0; i < O * I; i++) W[i] = (tk_rng_f01(&r) - 0.5f) * 0.2f;
    for (int i = 0; i < I; i++)     x[i] = tk_rng_f01(&r) - 0.5f;
    for (int o = 0; o < O; o++)
        tk_quantize_blocked(W + o * I, Wq + (size_t)o * TK_PACKED_BYTES(I),
                            ws + o * NB, I);
    tk_quantize_blocked(x, xq, xs, I);
    tk_linear_forward_blocked(Wq, ws, xq, xs, NULL, y, O, I, TK_ACT_IDENTITY);
    double err = 0, mag = 0;                /* against |w||x|, not a cancelling sum */
    for (int o = 0; o < O; o++) {
        double ref = 0, nw = 0, nx = 0;
        for (int i = 0; i < I; i++) {
            ref += (double)W[o * I + i] * x[i];
            nw  += (double)W[o * I + i] * W[o * I + i];
            nx  += (double)x[i] * x[i];
        }
        err += (y[o] - ref) * (y[o] - ref); mag += nw * nx;
    }
    const double rel = sqrt(err / mag);
    const double tol = TK_MANT_BITS >= 7 ? 1e-3 : TK_MANT_BITS >= 3 ? 1e-2
                     : TK_MANT_BITS == 2 ? 2e-2 : 5e-2;
    check_ok(rel < tol, "%s error %.2e of |w||x| (limit %.0e)", tk_dtype_name(), rel, tol);

    const float hostile[2] = { NAN, INFINITY };
    for (int k = 0; k < 2; k++) {
        W[I + 3] = hostile[k];                       /* row 1 only */
        tk_quantize_blocked(W + I, Wq + TK_PACKED_BYTES(I), ws + NB, I);
        tk_linear_forward_blocked(Wq, ws, xq, xs, NULL, y, O, I, TK_ACT_IDENTITY);
        check_ok(!isfinite(y[1]) && isfinite(y[0]) && isfinite(y[2]),
                 "a %s weight makes its own row non-finite", k ? "inf" : "nan");
    }
}

/* Every format, sizes around the kernel's 16 and both parities for packed fp4, and
 * rows of very different magnitude: the scales must bring them all into range. */
static void test_rows_accuracy(void) {
    printf("\nrow-scaled forward vs float32:\n");
    enum { O = 5, MAXI = 131 };
    static const int widths[] = { 1, 15, 16, 47, 64, MAXI };
    static float W[O * MAXI], x[MAXI], bias[O]; float y[O], scales[O];
    static tk_scalar_t Wq[O * MAXI];
    tk_rng r = tk_rng_seed(0xB105);
    double worst = 0;
    int contained = 1;
    for (size_t t = 0; t < sizeof widths / sizeof *widths; t++) {
        const int I = widths[t];
        double err = 0, mag = 0;
        for (int o = 0; o < O; o++) {
            const float size = o == 4 ? 0.0f : powf(1000.0f, (float)(o - 1));
            bias[o] = size * tk_rng_f01(&r);
            for (int i = 0; i < I; i++) W[o * I + i] = (tk_rng_f01(&r) - 0.5f) * size;
        }
        for (int i = 0; i < I; i++) x[i] = tk_rng_f01(&r) - 0.5f;
        tk_quantize_rows(W, Wq, scales, O, I);
        tk_linear_forward_rows(Wq, scales, x, bias, y, O, I, TK_ACT_IDENTITY);
        for (int o = 0; o < O; o++) {
            double ref = bias[o], nw = 0, nx = 0;
            for (int i = 0; i < I; i++) {
                ref += (double)W[o * I + i] * x[i];
                nw  += (double)W[o * I + i] * W[o * I + i];
                nx  += (double)x[i] * x[i];
            }
            const double size = nw * nx + (double)bias[o] * bias[o];
            if (size == 0) { contained &= y[o] == 0.0f; continue; }
            err += (y[o] - ref) * (y[o] - ref) / size; mag += 1;
        }
        if (sqrt(err / mag) > worst) worst = sqrt(err / mag);
        W[0] = NAN;                                  /* row 0 only */
        tk_quantize_rows(W, Wq, scales, O, I);
        tk_linear_forward_rows(Wq, scales, x, bias, y, O, I, TK_ACT_IDENTITY);
        contained &= !isfinite(y[0]) && isfinite(y[1]) && isfinite(y[3]);
    }
    const double tol = TK_MANT_BITS >= 7 ? 1e-3 : TK_MANT_BITS >= 3 ? 1e-2
                     : TK_MANT_BITS == 2 ? 2e-2 : 5e-2;
    check_ok(worst < tol, "%s error %.2e of |w||x| (limit %.0e)", tk_dtype_name(), worst, tol);
    check_ok(contained, "a zero row gives zero, a nan weight stays in its row");
}

/* The scale of a long row comes from a sample. The largest weight sits where the sample
 * does not look and must count all the same: left out, it is clipped, to inf in the
 * types that have one. */
static void test_rows_long(void) {
    enum { N = 5001 };
    static float w[N];
    static tk_scalar_t q[N];
    tk_rng r = tk_rng_seed(0x10A6);
    float scale;
    for (int i = 0; i < N; i++) w[i] = 0.1f * (tk_rng_f01(&r) - 0.5f);
    w[1] = 3.0f;
    tk_quantize_rows(w, q, &scale, 1, N);
    const float whole = TK_BLOCK_SCALED ? 3.0f / TK_MAX_MAG : 1.0f;     /* nothing clipped */
    double err = 0, ref = 0;
    for (int i = 0; i < N; i++) {
        const double e = (double)TK_TO_FLOAT(tk_packed_get(q, i)) * scale - w[i];
        const double f = (double)TK_TO_FLOAT(TK_FROM_FLOAT(w[i] / whole)) * whole - w[i];
        err += e * e; ref += f * f;
    }
    check_ok(err <= 1.05 * ref + 1e-12, "a long row: error %.1e, without clipping %.1e",
             err, ref);
}

/* NaN is intentionally NOT canonical: the encoders force a fixed quiet-NaN
 * pattern regardless of the input payload, so a signaling NaN gets quieted
 * rather than round-tripping bit-exact. */
static void test_nan_canonicalization(void) {
    printf("\nNaN canonicalization (signaling NaN -> fixed quiet pattern):\n");
    uint32_t snan_bits = 0x7F800001u;   /* exponent all-1, mantissa nonzero, quiet bit 0 */
    float snan = tk__u2f(snan_bits);
    check_ok(isnan(tk_bf16_to_float(tk_float_to_bf16(snan))),  "bf16(snan) is nan");
    check_ok(isnan(tk_fp16_to_float(tk_float_to_fp16(snan))),  "fp16(snan) is nan");
    check_ok(isnan(tk_t32_to_float(tk_float_to_t32(snan))),    "tekin32(snan) is nan");
    check_ok(isnan(tk_e5m2_to_float(tk_float_to_e5m2(snan))),  "e5m2(snan) is nan");
}

/* ---- rounding-tie behavior at exact halfway points ------------------------
 * Different encoders use different tie rules BY CONSTRUCTION, not oversight:
 * bf16 does explicit round-to-nearest-even bit arithmetic (+0x7FFF plus the
 * result's own low bit, see tk_float_to_bf16); fp16/tekin8/e5m2/tekin32 use
 * frexpf+lroundf, and C99 lround rounds exact halfway cases AWAY from zero,
 * not to even; fp4 has no arithmetic rounding at all -- tk_float_to_fp4 does
 * a nearest-VALUE search over 8 fixed magnitudes with a strict '<', so an
 * exact tie keeps the first (smaller-magnitude) candidate. None of this is a
 * bug -- each is a legitimate, different rounding convention -- but nothing
 * previously pinned WHICH convention each encoder uses, so a future change to
 * any one would drift silently. Values below verified by direct probe against
 * dtypes.c (see accompanying report) before writing these assertions. */
static void test_tie_breaking(void) {
    printf("\nrounding-tie behavior (format-specific, by construction):\n");

    /* bf16 RNE: float32 = 1.mmmmmmm 1 000...0 (round bit set, rest zero -- an
     * exact tie), once with the kept mantissa's LSB even, once odd. */
    tk_bf16_t be = tk_float_to_bf16(tk__u2f(0x3F808000u));   /* kept mantissa ...0 */
    tk_bf16_t bo = tk_float_to_bf16(tk__u2f(0x3F818000u));   /* kept mantissa ...1 */
    check_ok(be == 0x3F80 && bo == 0x3F82,
             "bf16 ties round to even (0x%04x, 0x%04x)", be, bo);

    /* tekin8 (E4M3): grid step 1/8 near 1.0; 1.0625 is the exact midpoint of
     * 1.0 (mantissa 000, even) and 1.125 (mantissa 001, odd) -- lroundf takes
     * it away from zero, to the ODD candidate, unlike bf16's round-to-even. */
    float t8p = tk_f8_to_float(tk_float_to_f8(1.0625f));
    float t8n = tk_f8_to_float(tk_float_to_f8(-1.0625f));
    check_ok(t8p == 1.125f && t8n == -1.125f,
             "tekin8 ties round away from zero (lroundf), not to even (%.4f, %.4f)",
             t8p, t8n);

    /* fp4: {0,.5,1,1.5,2,3,4,6}. 0.75 is the exact midpoint of 0.5 and 1.0;
     * the linear nearest-value search's strict '<' keeps the first
     * (lower-magnitude) match on a tie. */
    float f4p = tk_fp4_to_float(tk_float_to_fp4(0.75f));
    float f4n = tk_fp4_to_float(tk_float_to_fp4(-0.75f));
    check_ok(f4p == 0.5f && f4n == -0.5f,
             "fp4 ties round toward the lower-magnitude grid point (%.4f, %.4f)",
             f4p, f4n);
}

/* ---- tk_quantize: dst[i] == TK_FROM_FLOAT(src[i]) for every element ------- */
static void test_quantize(void) {
    printf("\ntk_quantize matches per-element TK_FROM_FLOAT:\n");
    enum { N = 9 };
    float src[N] = { 0.0f, -0.0f, 1.0f, -1.0f, 3.14159f, -100.0f, 0.01f, NAN, INFINITY };
    tk_scalar_t dst[N];
    tk_quantize(src, dst, N);
    int ok = 1;
    for (int i = 0; i < N; i++) {
        /* dst[i] and want are both defined as TK_FROM_FLOAT(src[i]) -- the
         * same deterministic function of the same input -- so they must
         * match bit-for-bit regardless of what that function does with NaN
         * (some formats preserve it, tekin8/fp4 clamp it to max finite
         * instead, per test_nonfinite/test_nan_canonicalization; either way
         * tk_quantize must reproduce it exactly, element by element). */
        tk_scalar_t want = TK_FROM_FLOAT(src[i]);
        if (memcmp(&dst[i], &want, sizeof want) != 0) {
            ok = 0; check_ok(0, "tk_quantize[%d] src=%.6g mismatch", i, src[i]);
        }
    }
    check_ok(ok, "tk_quantize(%d elems incl. 0/-0/nan/inf) == TK_FROM_FLOAT elementwise", N);

    tk_scalar_t sentinel = TK_FROM_FLOAT(42.0f), dst0 = sentinel;
    tk_quantize(src, &dst0, 0);
    check_ok(memcmp(&dst0, &sentinel, sizeof sentinel) == 0, "tk_quantize n=0 touches nothing");
}

/* ---- tk_dot: direct check across the tail/full-block boundary ------------ */
static void test_dot_direct(void) {
    printf("\ntk_dot direct check (n=0, tail-only, one block, block+tail):\n");
    /* Values chosen representable at every dtype's coarsest grid (fp4:
     * {0,.5,1,1.5,2,3,4,6}) so the comparison isolates reduction order, not
     * quantization noise -- same rationale as test_simd_kernel above. */
    static const float av[] = { 0.5f, 1.0f, 1.5f, 2.0f, 0.5f, 1.0f, 1.5f, 2.0f };
    static const float bv[] = { 1.0f, 0.5f, 2.0f, 1.0f, 1.0f, 0.5f, 2.0f, 1.0f };
    int sizes[] = { 0, 1, 3, 4, 7, 8 };
    for (unsigned s = 0; s < sizeof(sizes) / sizeof(*sizes); s++) {
        int n = sizes[s];
        tk_scalar_t a[8], b[8];
        for (int i = 0; i < (n ? n : 1); i++) { a[i] = TK_FROM_FLOAT(av[i]); b[i] = TK_FROM_FLOAT(bv[i]); }
        float ref = 0.0f;
        for (int i = 0; i < n; i++) ref += TK_TO_FLOAT(a[i]) * TK_TO_FLOAT(b[i]);
        float got = tk_dot(a, b, n);
        char lbl[16]; snprintf(lbl, sizeof lbl, "n=%d", n);
        check(lbl, got, ref, 1e-5f, 1e-5f);
    }
}

/* ---- NULL bias == an all-zero bias array, bit for bit -------------------- */
static void test_null_bias(void) {
    printf("\nNULL bias == zero bias array:\n");
    enum { O = 6, I = 9 };
    tk_scalar_t W[O * I], x[I], zero_b[O];
    tk_rng r = tk_rng_seed(555);
    for (int i = 0; i < O * I; i++) W[i] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    for (int i = 0; i < I; i++)     x[i] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    for (int i = 0; i < O; i++)     zero_b[i] = TK_FROM_FLOAT(0.0f);
    float y_null[O], y_zero[O];
    tk_linear_forward(W, x, NULL,   y_null, O, I, TK_ACT_TANH);
    tk_linear_forward(W, x, zero_b, y_zero, O, I, TK_ACT_TANH);
    check_ok(memcmp(y_null, y_zero, sizeof y_null) == 0,
             "NULL bias forward bit-identical to an all-zero bias array");
}

/* ---- degenerate dense shapes: out_dim=0, in_dim=0, n_samples=0 ----------- */
static void test_degenerate_shapes(void) {
    printf("\ndegenerate dense shapes (out_dim=0, in_dim=0, n_samples=0):\n");
    tk_scalar_t W[4] = { 0 }, x[4] = { 0 }, b[4];
    for (int i = 0; i < 4; i++) b[i] = TK_FROM_FLOAT(0.25f * (float)(i + 1));

    float y[4] = { 9.0f, 9.0f, 9.0f, 9.0f };
    tk_linear_forward(W, x, b, y, 0, 4, TK_ACT_RELU);   /* out_dim=0: no writes */
    check_ok(y[0] == 9.0f && y[1] == 9.0f && y[2] == 9.0f && y[3] == 9.0f,
             "out_dim=0 touches no output");

    float y2[4];
    tk_linear_forward(W, x, b, y2, 4, 0, TK_ACT_IDENTITY);  /* in_dim=0: y == bias */
    int ok = 1;
    for (int i = 0; i < 4; i++) if (y2[i] != TK_TO_FLOAT(b[i])) ok = 0;
    check_ok(ok, "in_dim=0 forward == bias alone (empty dot product is 0)");

    float Y[4] = { 7.0f, 7.0f, 7.0f, 7.0f };
    tk_linear_forward_batch(W, x, b, Y, 0, 4, 4, TK_ACT_RELU);  /* n_samples=0 */
    check_ok(Y[0] == 7.0f && Y[1] == 7.0f && Y[2] == 7.0f && Y[3] == 7.0f,
             "n_samples=0 batch forward touches no output");
}

/* ---- bitwise repeat-call determinism at a fixed thread count -------------
 * DESIGN.md: results are "bitwise reproducible for a fixed thread count".
 * Two calls with identical inputs at whatever MANTISSA_THREADS this process
 * uses must produce byte-identical output, not just close. Shape is above
 * TK_MT_MIN_WORK (600*600 = 360000 > 2^18) so the threaded path (and, for
 * backward with dx, the per-thread dx-partials reduction) is exercised
 * whenever the pool has more than one worker. */
static void test_repeat_call_determinism(void) {
    printf("\nrepeat-call bitwise determinism at a fixed thread count "
           "(MANTISSA_THREADS=%s):\n", getenv("MANTISSA_THREADS") ? getenv("MANTISSA_THREADS") : "(default)");
    enum { O = 600, I = 600 };
    tk_scalar_t *Wl = malloc(sizeof(tk_scalar_t) * O * I);
    tk_scalar_t *xl = malloc(sizeof(tk_scalar_t) * I);
    tk_scalar_t *bl = malloc(sizeof(tk_scalar_t) * O);
    float *y1 = malloc(sizeof(float) * O), *y2 = malloc(sizeof(float) * O);
    if (!Wl || !xl || !bl || !y1 || !y2) {
        check_ok(0, "repeat-call determinism: alloc failed");
    } else {
        tk_rng r = tk_rng_seed(909);
        for (int k = 0; k < O * I; k++) Wl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
        for (int k = 0; k < I; k++)     xl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
        for (int k = 0; k < O; k++)     bl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);

        tk_linear_forward(Wl, xl, bl, y1, O, I, TK_ACT_TANH);
        tk_linear_forward(Wl, xl, bl, y2, O, I, TK_ACT_TANH);
        check_ok(memcmp(y1, y2, sizeof(float) * O) == 0,
                 "tk_linear_forward: identical inputs -> identical bits, twice");

        float *z = malloc(sizeof(float) * O), *dy = malloc(sizeof(float) * O);
        float *dW1 = malloc(sizeof(float) * O * I), *dW2 = malloc(sizeof(float) * O * I);
        float *db1 = malloc(sizeof(float) * O), *db2 = malloc(sizeof(float) * O);
        float *dx1 = malloc(sizeof(float) * I), *dx2 = malloc(sizeof(float) * I);
        if (!z || !dy || !dW1 || !dW2 || !db1 || !db2 || !dx1 || !dx2) {
            check_ok(0, "repeat-call determinism (backward): alloc failed");
        } else {
            for (int k = 0; k < O; k++) { z[k] = tk_rng_f01(&r) - 0.5f; dy[k] = tk_rng_f01(&r) - 0.5f; }
            tk_linear_backward(Wl, xl, z, dy, dW1, db1, dx1, O, I, TK_ACT_TANH);
            tk_linear_backward(Wl, xl, z, dy, dW2, db2, dx2, O, I, TK_ACT_TANH);
            check_ok(memcmp(dW1, dW2, sizeof(float) * O * I) == 0
                  && memcmp(db1, db2, sizeof(float) * O) == 0
                  && memcmp(dx1, dx2, sizeof(float) * I) == 0,
                  "tk_linear_backward (with dx): identical inputs -> identical bits, twice");
        }
        free(z); free(dy); free(dW1); free(dW2); free(db1); free(db2); free(dx1); free(dx2);
    }
    free(Wl); free(xl); free(bl); free(y1); free(y2);
}

/* ---- batch forward, serial path (below the multithread threshold) -------- */
static void test_batch_forward_serial(void) {
    printf("\ntk_linear_forward_batch (serial path, small shape) vs per-sample:\n");
    enum { NS = 3, O = 12, I = 10 };   /* O*I = 120, far below TK_MT_MIN_WORK */
    tk_scalar_t Wl[O * I], Xl[NS * I];
    float Yb[NS * O], ys[O];
    tk_rng r = tk_rng_seed(41);
    for (int k = 0; k < O * I; k++)  Wl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    for (int k = 0; k < NS * I; k++) Xl[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    tk_linear_forward_batch(Wl, Xl, NULL, Yb, NS, O, I, TK_ACT_SIGMOID);
    int ok = 1;
    for (int s = 0; s < NS; s++) {
        tk_linear_forward(Wl, Xl + (size_t)s * I, NULL, ys, O, I, TK_ACT_SIGMOID);
        for (int o = 0; o < O; o++) if (fabsf(Yb[s * O + o] - ys[o]) > 1e-5f) ok = 0;
    }
    check_ok(ok, "serial batch forward == per-sample (small shape, NS=%d)", NS);

    tk_scalar_t X1[I];
    for (int k = 0; k < I; k++) X1[k] = TK_FROM_FLOAT(tk_rng_f01(&r) - 0.5f);
    float Yone[O];
    tk_linear_forward_batch(Wl, X1, NULL, Yone, 1, O, I, TK_ACT_SIGMOID);
    tk_linear_forward(Wl, X1, NULL, ys, O, I, TK_ACT_SIGMOID);
    ok = 1;
    for (int o = 0; o < O; o++) if (fabsf(Yone[o] - ys[o]) > 1e-5f) ok = 0;
    check_ok(ok, "batch forward NS=1 == per-sample");
}

int main(void) {
    printf("Active storage type: %s (%d bytes)\n\n", tk_dtype_name(), tk_scalar_size());

    test_roundtrips();
    test_and_perceptron();
    test_simd_kernel();
    test_nonfinite();
    test_forward_f32();
    test_threaded_layer();
    test_large_forward();
    test_batch_forward();
    test_sr_unbiased();
    test_sr_unbiased_subnormal();
    test_edge_bitpatterns();
    test_all_narrow_patterns();
    test_blocked_accuracy();
    test_rows_accuracy();
    test_rows_long();
    test_nan_canonicalization();
    test_tie_breaking();
    test_quantize();
    test_dot_direct();
    test_null_bias();
    test_degenerate_shapes();
    test_repeat_call_determinism();
    test_batch_forward_serial();
#if TK_MANT_BITS < 23 && TK_SUB_SHIFT <= 30
    test_sr_unbiased_own_subnormal();
#endif
    test_sr_array();
    test_sr_accumulates();

    printf("\n%s\n", failures ? "FAILED" : "ALL PASSED");
    return failures ? 1 : 0;
}

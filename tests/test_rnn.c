/* The recurrence against a plain float64 version of itself. */
#include "rnn.h"
#include "conv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int ok, const char *what, double value) {
    printf("  %s %s (%.1e)\n", ok ? "[OK]" : "[!!]", what, value);
    failures += !ok;
}

/* n values in exactly n floats, so that a sanitizer sees any access past the end */
static float *values(size_t n, float scale) {
    float *p = malloc(n * sizeof *p);
    if (!p) abort();
    for (size_t i = 0; i < n; i++) p[i] = scale * (float)(rand() % 2001 - 1000) / 1000.0f;
    return p;
}

static double worst(const float *a, const double *b, size_t n) {
    double off = 0.0, top = 1e-30;
    for (size_t i = 0; i < n; i++) {
        top = fmax(top, fabs(b[i]));
        const double e = fabs(a[i] - b[i]);
        if (!(e <= off)) off = e;                /* a nan counts as an error */
    }
    return off / top;
}

static void test_recurrence(void) {
    static const int shapes[][4] = {             /* steps, n, d, u; the last few reach the unit */
        { 1, 1, 3, 5 }, { 7, 4, 3, 5 }, { 3, 1, 8, 64 }, { 5, 9, 1, 33 },
        { 1, 32, 64, 256 }, { 9, 32, 64, 96 }, { 6, 33, 17, 80 }, { 20, 5, 40, 100 },
    };
    double bad_h = 0.0, bad_z = 0.0, bad_x = 0.0;
    int same = 1;
    for (size_t t = 0; t < sizeof shapes / sizeof *shapes; t++) {
        const int T = shapes[t][0], n = shapes[t][1], d = shapes[t][2], u = shapes[t][3], k = d + u;
        const size_t nh = (size_t)T * n * u, nx = (size_t)T * n * d;
        float *W = values((size_t)u * k, 1.5f / sqrtf((float)k)), *b = values(u, 0.2f);
        float *X = values(nx, 1.0f), *h0 = values((size_t)n * u, 1.0f), *dH = values(nh, 1.0f);
        float *in = values((size_t)T * n * k, 1.0f), *H = values(nh, 1.0f);
        float *dZ = values(nh, 1.0f), *dX = values(nx, 1.0f);
        double *h = calloc(nh, sizeof *h), *z = calloc(nh, sizeof *z), *x = calloc(nx, sizeof *x);
        double *back = calloc((size_t)n * u, sizeof *back);
        if (!h || !z || !x || !back) abort();

        tk_rnn_forward_f32(W, b, X, h0, in, H, T, n, d, u);
        for (int s = 0; s < T; s++)
            for (int i = 0; i < n; i++)
                for (int o = 0; o < u; o++) {
                    double sum = b[o];
                    const float *w = W + (size_t)o * k;
                    for (int j = 0; j < d; j++) sum += (double)w[j] * X[((size_t)s * n + i) * d + j];
                    for (int j = 0; j < u; j++)
                        sum += w[d + j] * (s ? h[((size_t)(s - 1) * n + i) * u + j]
                                             : (double)h0[(size_t)i * u + j]);
                    h[((size_t)s * n + i) * u + o] = tanh(sum);
                }
        bad_h = fmax(bad_h, worst(H, h, nh));

        if (!tk_rnn_backward_f32(W, H, dH, dZ, dX, T, n, d, u)) abort();
        for (int s = T - 1; s >= 0; s--) {
            for (size_t i = 0; i < (size_t)n * u; i++) {
                const size_t at = (size_t)s * n * u + i;
                z[at] = (dH[at] + back[i]) * (1.0 - (double)H[at] * H[at]);
            }
            memset(back, 0, (size_t)n * u * sizeof *back);
            for (int i = 0; i < n; i++)
                for (int o = 0; o < u; o++) {
                    const double g = z[((size_t)s * n + i) * u + o];
                    const float *w = W + (size_t)o * k;
                    for (int j = 0; j < d; j++) x[((size_t)s * n + i) * d + j] += g * w[j];
                    for (int j = 0; j < u; j++) back[(size_t)i * u + j] += g * w[d + j];
                }
        }
        bad_z = fmax(bad_z, worst(dZ, z, nh));
        bad_x = fmax(bad_x, worst(dX, x, nx));

        if (!tk_rnn_backward_f32(W, H, dH, H, NULL, T, n, d, u)) abort();   /* in place */
        same &= !memcmp(H, dZ, nh * sizeof *H);
        float *const bufs[] = { W, b, X, h0, dH, in, H, dZ, dX };
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
        free(h); free(z); free(x); free(back);
    }
    check(bad_h < 3e-6, "states match float64", bad_h);
    check(bad_z < 3e-6, "gradients of the states match float64", bad_z);
    check(bad_x < 3e-6, "gradients of the inputs match float64", bad_x);
    check(same, "same bits in place and without dX", 0.0);
}

static void test_embedding(void) {
    const int32_t ids[] = { 1, 3, 1, 0 }, bad[] = { 1, 4 };
    const float dY[] = { 1, 2, 3, 4, 5, 6, 7, 8 }, want[] = { 7, 8, 6, 8, 0, 0, 3, 4 };
    float dW[8] = { 9 };
    check(tk_embedding_backward_f32(ids, dY, dW, 4, 4, 2) && !memcmp(dW, want, sizeof want),
          "embedding: rows add up", 0.0);
    check(!tk_embedding_backward_f32(bad, dY, dW, 2, 4, 2) && !memcmp(dW, want, sizeof want),
          "embedding: a bad id is refused before any write", 0.0);
}

int main(void) {
    srand(3);
    test_recurrence();
    test_embedding();
    printf("\n%s\n", failures ? "FAILED" : "ALL PASSED");
    return failures != 0;
}

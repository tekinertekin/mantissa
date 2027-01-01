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
        { 1, 32, 64, 256 }, { 19, 32, 64, 96 }, { 6, 33, 17, 80 }, { 120, 5, 40, 100 },
        { 3, 300, 7, 20 },
    };
    double bad_h = 0.0, bad_w = 0.0, bad_x = 0.0;
    for (size_t t = 0; t < sizeof shapes / sizeof *shapes; t++) {
        const int T = shapes[t][0], n = shapes[t][1], d = shapes[t][2], u = shapes[t][3], k = d + u;
        const size_t nh = (size_t)T * n * u, nx = (size_t)T * n * d;
        float *W = values((size_t)u * k, 1.5f / sqrtf((float)k)), *b = values(u, 0.2f);
        float *X = values(nx, 1.0f), *h0 = values((size_t)n * u, 1.0f), *dH = values(nh, 1.0f);
        float *H = values(nh, 1.0f), *dX = values(nx, 1.0f);
        float *dW = values((size_t)u * k, 1.0f), *db = values(u, 1.0f);
        double *h = calloc(nh, sizeof *h), *z = calloc(nh, sizeof *z), *x = calloc(nx, sizeof *x);
        double *back = calloc((size_t)n * u, sizeof *back);
        double *w64 = calloc((size_t)u * k, sizeof *w64), *b64 = calloc(u, sizeof *b64);
        if (!h || !z || !x || !back || !w64 || !b64) abort();

        if (!tk_rnn_forward_f32(W, b, X, h0, H, T, n, d, u)) abort();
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

        if (!tk_rnn_backward_f32(W, X, h0, H, dH, dW, db, dX, T, n, d, u)) abort();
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
                    const float *before = s ? H + ((size_t)(s - 1) * n + i) * u : h0 + (size_t)i * u;
                    for (int j = 0; j < d; j++) w64[(size_t)o * k + j] += g * X[((size_t)s * n + i) * d + j];
                    for (int j = 0; j < u; j++) w64[(size_t)o * k + d + j] += g * before[j];
                    b64[o] += g;
                }
        }
        bad_w = fmax(bad_w, fmax(worst(dW, w64, (size_t)u * k), worst(db, b64, u)));
        bad_x = fmax(bad_x, worst(dX, x, nx));

        float *const bufs[] = { W, b, X, h0, dH, H, dX, dW, db };
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
        free(h); free(z); free(x); free(back); free(w64); free(b64);
    }
    check(bad_h < 3e-6, "states match float64", bad_h);
    check(bad_w < 3e-6, "gradients of the weights match float64", bad_w);
    check(bad_x < 3e-6, "gradients of the inputs match float64", bad_x);
}

static double sigmoid(double v) { return 1.0 / (1.0 + exp(-v)); }

/* sum(G * states) of the GRU written out in float64 */
static double gru_value(const float *W, const float *U, const float *b, const float *X,
                        const float *h0, const float *G, double *states,
                        int T, int n, int d, int u) {
    double total = 0.0, *h = malloc((size_t)u * sizeof *h), *next = malloc((size_t)u * sizeof *h);
    if (!h || !next) abort();
    for (int i = 0; i < n; i++) {
        for (int o = 0; o < u; o++) h[o] = h0[(size_t)i * u + o];
        for (int t = 0; t < T; t++) {
            const size_t at = (size_t)t * n + i;
            for (int o = 0; o < u; o++) {
                double a[3], c[3];
                for (int g = 0; g < 3; g++) {
                    const size_t row = (size_t)g * u + o;
                    a[g] = b[row]; c[g] = 0.0;
                    for (int j = 0; j < d; j++) a[g] += (double)W[row * d + j] * X[at * d + j];
                    for (int j = 0; j < u; j++) c[g] += (double)U[row * u + j] * h[j];
                }
                const double z = sigmoid(a[1] + c[1]);
                next[o] = (1.0 - z) * tanh(a[2] + sigmoid(a[0] + c[0]) * c[2]) + z * h[o];
                total += G[at * u + o] * next[o];
                if (states) states[at * u + o] = next[o];
            }
            memcpy(h, next, (size_t)u * sizeof *h);
        }
    }
    free(h); free(next);
    return total;
}

/* States against float64, gradients against central differences at a few weights. */
static void test_gru(void) {
    static const int shapes[][4] = {             /* steps, n, d, u; the last two reach the unit */
        { 1, 1, 3, 5 }, { 7, 4, 3, 5 }, { 5, 9, 1, 33 }, { 19, 16, 20, 48 }, { 3, 33, 17, 70 },
    };
    double bad_h = 0.0, bad_g = 0.0;
    for (size_t t = 0; t < sizeof shapes / sizeof *shapes; t++) {
        const int T = shapes[t][0], n = shapes[t][1], d = shapes[t][2], u = shapes[t][3];
        const size_t step = (size_t)n * u, nh = T * step, nW = (size_t)3 * u * d, nU = (size_t)3 * u * u;
        float *W = values(nW, 1.0f / sqrtf((float)d)), *U = values(nU, 1.5f / sqrtf((float)u));
        float *b = values((size_t)3 * u, 0.3f), *X = values((size_t)T * n * d, 1.0f);
        float *S = values(nh + step, 1.0f), *A = values(3 * nh, 1.0f), *M = values(nh, 1.0f);
        float *G = values(nh, 1.0f), *dW = values(nW, 1.0f), *dU = values(nU, 1.0f);
        float *db = values((size_t)3 * u, 1.0f), *h0 = malloc(step * sizeof *h0);
        double *states = malloc(nh * sizeof *states);
        if (!h0 || !states) abort();
        memcpy(h0, S, step * sizeof *h0);

        if (!tk_gru_forward_f32(W, U, b, X, S, A, M, T, n, d, u)) abort();
        gru_value(W, U, b, X, h0, G, states, T, n, d, u);
        bad_h = fmax(bad_h, worst(S + step, states, nh));

        if (!tk_gru_backward_f32(U, S, G, A, M, dU, T, n, u)) abort();
        tk_linear_backward_batch_f32(W, X, A, A, dW, db, NULL, T * n, 3 * u, d, TK_ACT_IDENTITY);
        float *const of[] = { W, U, b }, *const grad[] = { dW, dU, db };
        const size_t count[] = { nW, nU, (size_t)3 * u };
        for (int p = 0; p < 3; p++) {
            double top = 0.0;
            for (size_t i = 0; i < count[p]; i++) top = fmax(top, fabs(grad[p][i]));
            for (int k = 0; k < 24; k++) {
                float *w = of[p] + (size_t)rand() % count[p];
                const float keep = *w;
                *w = keep + 0x1p-8f;
                const double up = gru_value(W, U, b, X, h0, G, NULL, T, n, d, u), hi = *w;
                *w = keep - 0x1p-8f;
                const double down = gru_value(W, U, b, X, h0, G, NULL, T, n, d, u), lo = *w;
                *w = keep;
                bad_g = fmax(bad_g, fabs((up - down) / (hi - lo) - grad[p][w - of[p]]) / top);
            }
        }
        float *const bufs[] = { W, U, b, X, S, A, M, G, dW, dU, db, h0 };
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
        free(states);
    }
    check(bad_h < 3e-6, "GRU: states match float64", bad_h);
    check(bad_g < 2e-4, "GRU: gradients match differences", bad_g);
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
    test_gru();
    test_embedding();
    printf("\n%s\n", failures ? "FAILED" : "ALL PASSED");
    return failures != 0;
}

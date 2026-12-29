/* Recurrences over a whole sequence. A step is dense products, so what is gained here
 * is around them: the weights are rearranged once for all steps instead of in each. */
#include "rnn.h"
#include "conv.h"
#include "sme.h"

#include <stdlib.h>
#include <string.h>

/* W is worth rearranging for the matrix unit if a step is big enough and there are
 * enough of them; a single step of one sample, as in sampling text, is neither. */
static int unit_pays(int steps, int n, int u, int k) {
    return (size_t)steps * n >= 16 && (size_t)n * u * k >= (size_t)1 << 15 && tk_sme_present();
}

void tk_rnn_forward_f32(const float *W, const float *b, const float *X,
                        const float *h0, float *in, float *H,
                        int steps, int n, int d, int u) {
    const int k = d + u;
    const size_t in_step = (size_t)n * k, out_step = (size_t)n * u;
    float *Wt = NULL, *pack = NULL;
    if (unit_pays(steps, n, u, k)) {
        Wt = tk_sme_scratch((size_t)k * u);
        pack = tk_sme_scratch((size_t)k * TK_SME_PANEL);
    }
    const int unit = Wt && pack;
    if (unit) tk_sme_transpose(W, Wt, u, k);

    const float *h = h0;
    for (int t = 0; t < steps; t++) {
        const float *x = X + t * (size_t)n * d;
        float *joined = in + t * in_step, *out = H + t * out_step;
        for (int i = 0; i < n; i++) {
            memcpy(joined + (size_t)i * k, x + (size_t)i * d, (size_t)d * sizeof *in);
            memcpy(joined + (size_t)i * k + d, h + (size_t)i * u, (size_t)u * sizeof *in);
        }
        if (unit) {
            tk_sme_matmul(joined, Wt, out, n, k, u, pack);
            for (int i = 0; i < n; i++) {
                float *restrict row = out + (size_t)i * u;
                for (int o = 0; o < u; o++) row[o] += b[o];
            }
            tk_activate(out, n * u, TK_ACT_TANH);
        } else {
            tk_linear_forward_batch_f32(W, joined, b, NULL, out, n, u, k, TK_ACT_TANH);
        }
        h = out;
    }
    free(Wt); free(pack);
}

int tk_rnn_backward_f32(const float *W, const float *H, const float *dH,
                        float *dZ, float *dX, int steps, int n, int d, int u) {
    const int k = d + u, unit = unit_pays(steps, n, u, k);
    const size_t step = (size_t)n * u;
    /* din = dZ W for one step: the gradient of x[t] and, behind it, of h[t-1] */
    float *din = tk_sme_scratch((size_t)n * k);
    float *extra = tk_sme_scratch(unit ? (size_t)u * TK_SME_PANEL : (size_t)k * u);
    if (!din || !extra) { free(din); free(extra); return 0; }
    if (!unit)
        for (int o = 0; o < u; o++)
            for (int j = 0; j < k; j++) extra[(size_t)j * u + o] = W[(size_t)o * k + j];

    memset(din, 0, (size_t)n * k * sizeof *din);
    for (int t = steps - 1; t >= 0; t--) {
        const float *g = dH + t * step, *h = H + t * step;
        float *z = dZ + t * step;
        for (int i = 0; i < n; i++) {
            const float *later = din + (size_t)i * k + d;
            for (int o = 0; o < u; o++) {
                const size_t at = (size_t)i * u + o;
                z[at] = (g[at] + later[o]) * (1.0f - h[at] * h[at]);
            }
        }
        if (unit) tk_sme_matmul(z, W, din, n, u, k, extra);
        else tk_linear_forward_batch_f32(extra, z, NULL, NULL, din, n, k, u, TK_ACT_IDENTITY);
        for (int i = 0; dX && i < n; i++)
            memcpy(dX + (t * (size_t)n + i) * d, din + (size_t)i * k, (size_t)d * sizeof *dX);
    }
    free(din); free(extra);
    return 1;
}

/* The two parts of a state update that need no matrix, for one sample. */
static void gru_gates(const float *restrict h, float *restrict a, const float *restrict b,
                      float *restrict next, int u) {
    float *restrict r = a, *restrict z = a + u, *restrict m = a + 2 * u;
    const float *restrict bm = b + 2 * u;
    for (int o = 0; o < 2 * u; o++) a[o] += b[o];
    tk_activate(a, 2 * u, TK_ACT_SIGMOID);
    for (int o = 0; o < u; o++) m[o] += r[o] * bm[o];
    tk_activate(m, u, TK_ACT_TANH);
    for (int o = 0; o < u; o++) next[o] = m[o] + z[o] * (h[o] - m[o]);
}

/* g: gradient of the new state on entry, on return the part of it that reaches the old
 * state directly, past the gates. */
static void gru_gates_back(const float *restrict h, float *restrict a, float *restrict b,
                           float *restrict g, int u) {
    for (int o = 0; o < u; o++) {
        const float r = a[o], z = a[u + o], m = a[2 * u + o];
        const float dm = g[o] * (1.0f - z) * (1.0f - m * m);
        const float dz = g[o] * (h[o] - m) * z * (1.0f - z);
        const float dr = dm * b[2 * u + o] * r * (1.0f - r);
        a[o] = b[o] = dr;
        a[u + o] = b[u + o] = dz;
        a[2 * u + o] = dm;
        b[2 * u + o] = dm * r;
        g[o] *= z;
    }
}

void tk_gru_forward_f32(const float *W, const float *U, const float *b,
                        const float *X, float *S, float *A, float *B,
                        int steps, int n, int d, int u) {
    const int g = 3 * u;
    const size_t step = (size_t)n * u, wide = (size_t)n * g;
    /* the inputs of all steps are known, so their product is one batch */
    tk_linear_forward_batch_f32(W, X, b, NULL, A, steps * n, g, d, TK_ACT_IDENTITY);

    float *Ut = NULL, *pack = NULL;
    if (unit_pays(steps, n, g, u)) {
        Ut = tk_sme_scratch((size_t)u * g);
        pack = tk_sme_scratch((size_t)u * TK_SME_PANEL);
    }
    const int unit = Ut && pack;
    if (unit) tk_sme_transpose(U, Ut, g, u);
    for (int t = 0; t < steps; t++) {
        const float *h = S + t * step;
        float *a = A + t * wide, *bt = B + t * wide;
        if (unit) tk_sme_matmul(h, Ut, bt, n, u, g, pack);
        else tk_linear_forward_batch_f32(U, h, NULL, NULL, bt, n, g, u, TK_ACT_IDENTITY);
        for (int i = 0; i < n; i++)
            gru_gates(h + (size_t)i * u, a + (size_t)i * g, bt + (size_t)i * g,
                      S + (t + 1) * step + (size_t)i * u, u);
    }
    free(Ut); free(pack);
}

int tk_gru_backward_f32(const float *U, const float *S, const float *dH,
                        float *A, float *B, int steps, int n, int u) {
    const int g = 3 * u, unit = unit_pays(steps, n, g, u);
    const size_t step = (size_t)n * u, wide = (size_t)n * g;
    float *through = tk_sme_scratch(step);       /* gradient of h by way of h U^T */
    float *grad = tk_sme_scratch(step);
    float *extra = tk_sme_scratch(unit ? (size_t)g * TK_SME_PANEL : (size_t)u * g);
    if (!through || !grad || !extra) { free(through); free(grad); free(extra); return 0; }
    if (!unit)
        for (int o = 0; o < g; o++)
            for (int j = 0; j < u; j++) extra[(size_t)j * g + o] = U[(size_t)o * u + j];

    memset(through, 0, step * sizeof *through);
    memset(grad, 0, step * sizeof *grad);
    for (int t = steps - 1; t >= 0; t--) {
        const float *from = dH + t * step, *h = S + t * step;
        float *a = A + t * wide, *b = B + t * wide;
        for (size_t i = 0; i < step; i++) grad[i] += from[i] + through[i];
        for (int i = 0; i < n; i++)
            gru_gates_back(h + (size_t)i * u, a + (size_t)i * g, b + (size_t)i * g,
                           grad + (size_t)i * u, u);
        if (t == 0) break;
        if (unit) tk_sme_matmul(b, U, through, n, g, u, extra);
        else tk_linear_forward_batch_f32(extra, b, NULL, NULL, through, n, u, g,
                                         TK_ACT_IDENTITY);
    }
    free(through); free(grad); free(extra);
    return 1;
}

int tk_embedding_backward_f32(const int32_t *ids, const float *dY, float *dW,
                              int n, int rows, int dim) {
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= rows) return 0;
    memset(dW, 0, (size_t)rows * dim * sizeof *dW);
    for (int i = 0; i < n; i++) {
        float *restrict to = dW + (size_t)ids[i] * dim;
        const float *restrict from = dY + (size_t)i * dim;
        for (int j = 0; j < dim; j++) to[j] += from[j];
    }
    return 1;
}

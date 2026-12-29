/* Elman recurrence over a whole sequence. One step is a dense layer, so what is
 * gained here is around it: W is rearranged once for all steps instead of in each. */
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

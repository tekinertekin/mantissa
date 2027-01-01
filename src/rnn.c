/* Recurrences over a whole sequence. A step is dense products, so what is gained here
 * is around them: the weights are rearranged once for all steps instead of in each, and
 * the samples of a batch, which never meet, go through the sequence on several cores. */
#include "rnn.h"
#include "conv.h"
#include "pool.h"
#include "sme.h"

#include <stdlib.h>
#include <string.h>

/* X W^T (turned) or X W for a W that stays the same from step to step. */
typedef struct {
    const float *M;              /* W, or its transpose, whichever the kernel reads */
    float *copy, *pack;
    int k, m, unit, workers;     /* X is n x k, the product n x m */
} product;

/* Samples per worker: they fill a tile of the matrix unit. While one worker is busy with
 * the activations another has the unit, so a few are enough. */
enum { TK_RNN_SAMPLES = 16, TK_RNN_WORKERS = 4 };

static int least(int a, int b) { return a < b ? a : b; }

/* The unit pays if a step is big enough and there are enough of them; a single step of
 * one sample, as in sampling text, is neither. Returns 0 if there was no memory. */
static int product_make(product *p, const float *W, int rows, int cols, int turned,
                        int steps, int n) {
    p->k = turned ? cols : rows;
    p->m = turned ? rows : cols;
    p->M = W;
    p->copy = p->pack = NULL;
    p->workers = 1;
    p->unit = (size_t)steps * n >= 16 && (size_t)n * rows * cols >= (size_t)1 << 15
           && tk_sme_present();
    if (p->unit) {
        p->workers = least(least(n / TK_RNN_SAMPLES, TK_RNN_WORKERS), tk_num_threads());
        if (p->workers < 1) p->workers = 1;
        p->pack = tk_sme_scratch((size_t)p->workers * p->k * TK_SME_PANEL);
        if (!p->pack) return 0;
    }
    if (p->unit != turned) return 1;
    p->copy = tk_sme_scratch((size_t)rows * cols);
    if (!p->copy) { free(p->pack); return 0; }
    if (p->unit) tk_sme_transpose(W, p->copy, rows, cols);
    else
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) p->copy[(size_t)j * rows + i] = W[(size_t)i * cols + j];
    p->M = p->copy;
    return 1;
}
static void product_free(product *p) { free(p->copy); free(p->pack); }

static void multiply(const product *p, const float *X, float *Y, int n, int worker) {
    if (p->unit)
        tk_sme_matmul(X, p->M, Y, n, p->k, p->m, p->pack + (size_t)worker * p->k * TK_SME_PANEL);
    else
        tk_linear_forward_batch_f32(p->M, X, NULL, NULL, Y, n, p->m, p->k, TK_ACT_IDENTITY);
}

/* fn(job, from, to, worker) for all samples, `from` to `to` through all steps at once. */
static void for_samples(const product *p, int n, tk_row_fn fn, void *job) {
    if (p->workers > 1) tk_parallel_for_n(n, TK_RNN_SAMPLES, p->workers, fn, job);
    else fn(job, 0, n, 0);
}

typedef struct {
    product by;
    const float *b, *X, *h0;
    float *in, *H;
    int steps, n, d, u;
} rnn_forward;

static void rnn_forward_samples(void *job, int from, int to, int worker) {
    const rnn_forward *c = job;
    const int d = c->d, u = c->u, k = d + u;
    const float *h = c->h0;
    for (int t = 0; t < c->steps; t++) {
        const float *x = c->X + (size_t)t * c->n * d;
        float *in = c->in + (size_t)t * c->n * k, *out = c->H + (size_t)t * c->n * u;
        for (int i = from; i < to; i++) {
            memcpy(in + (size_t)i * k, x + (size_t)i * d, (size_t)d * sizeof *x);
            memcpy(in + (size_t)i * k + d, h + (size_t)i * u, (size_t)u * sizeof *h);
        }
        multiply(&c->by, in + (size_t)from * k, out + (size_t)from * u, to - from, worker);
        for (int i = from; i < to; i++) {
            float *restrict row = out + (size_t)i * u;
            for (int o = 0; o < u; o++) row[o] += c->b[o];
            tk_activate(row, u, TK_ACT_TANH);
        }
        h = out;
    }
}

void tk_rnn_forward_f32(const float *W, const float *b, const float *X,
                        const float *h0, float *in, float *H,
                        int steps, int n, int d, int u) {
    rnn_forward c = { .b = b, .X = X, .h0 = h0, .in = in, .H = H,
                      .steps = steps, .n = n, .d = d, .u = u };
    if (!product_make(&c.by, W, u, d + u, 1, steps, n))
        c.by = (product){ .M = W, .k = d + u, .m = u, .workers = 1 };
    for_samples(&c.by, n, rnn_forward_samples, &c);
    product_free(&c.by);
}

/* dz = (g + dz) (1 - h^2) for one sample: dz arrives holding what the step after sent
 * back. It is scratch of ours, so the caller's dZ may be H or dH without this loop
 * falling back to one element at a time. */
static void through_tanh(float *restrict dz, const float *restrict g,
                         const float *restrict h, int u) {
    for (int o = 0; o < u; o++) dz[o] = (g[o] + dz[o]) * (1.0f - h[o] * h[o]);
}

typedef struct {
    product by;
    const float *H, *dH;
    float *dZ, *dX;
    float *din;                  /* dZ W for one step: the gradients of x[t] and of h[t-1] */
    int steps, n, d, u;
} rnn_backward;

static void rnn_backward_samples(void *job, int from, int to, int worker) {
    const rnn_backward *c = job;
    const int d = c->d, u = c->u, k = d + u;
    for (int t = c->steps - 1; t >= 0; t--) {
        const size_t step = (size_t)t * c->n * u;
        for (int i = from; i < to; i++) {
            float *later = c->din + (size_t)i * k + d;
            through_tanh(later, c->dH + step + (size_t)i * u, c->H + step + (size_t)i * u, u);
            memcpy(c->dZ + step + (size_t)i * u, later, (size_t)u * sizeof *later);
        }
        multiply(&c->by, c->dZ + step + (size_t)from * u, c->din + (size_t)from * k, to - from, worker);
        for (int i = from; c->dX && i < to; i++)
            memcpy(c->dX + ((size_t)t * c->n + i) * d, c->din + (size_t)i * k,
                   (size_t)d * sizeof(float));
    }
}

int tk_rnn_backward_f32(const float *W, const float *H, const float *dH,
                        float *dZ, float *dX, int steps, int n, int d, int u) {
    const size_t size = (size_t)n * (d + u);
    rnn_backward c = { .H = H, .dH = dH, .dZ = dZ, .dX = dX, .din = tk_sme_scratch(size),
                       .steps = steps, .n = n, .d = d, .u = u };
    if (!c.din || !product_make(&c.by, W, u, d + u, 0, steps, n)) { free(c.din); return 0; }
    memset(c.din, 0, size * sizeof(float));
    for_samples(&c.by, n, rnn_backward_samples, &c);
    product_free(&c.by);
    free(c.din);
    return 1;
}

/* The two parts of a state update that need no matrix, for one sample. The gates of a
 * row come as separate arguments: that is what tells the compiler they do not overlap,
 * and without it these loops are not vectorized. rz is r, then z. */
static void gru_gates(const float *restrict h, float *restrict rz, float *restrict m,
                      const float *restrict b, float *restrict next, int u) {
    const float *z = rz + u, *bm = b + 2 * u;
    for (int o = 0; o < 2 * u; o++) rz[o] += b[o];
    tk_activate(rz, 2 * u, TK_ACT_SIGMOID);
    for (int o = 0; o < u; o++) m[o] += rz[o] * bm[o];
    tk_activate(m, u, TK_ACT_TANH);
    for (int o = 0; o < u; o++) next[o] = m[o] + z[o] * (h[o] - m[o]);
}

/* g: gradient of the new state on entry, on return the part of it that reaches the old
 * state directly, past the gates. a and b are the three gates of A and of B. */
static void gru_gates_back(const float *restrict h,
                           float *restrict ar, float *restrict az, float *restrict am,
                           float *restrict br, float *restrict bz, float *restrict bm,
                           float *restrict g, int u) {
    for (int o = 0; o < u; o++) {
        const float r = ar[o], z = az[o], m = am[o];
        const float dm = g[o] * (1.0f - z) * (1.0f - m * m);
        const float dz = g[o] * (h[o] - m) * z * (1.0f - z);
        const float dr = dm * bm[o] * r * (1.0f - r);
        ar[o] = br[o] = dr;
        az[o] = bz[o] = dz;
        am[o] = dm;
        bm[o] = dm * r;
        g[o] *= z;
    }
}

typedef struct {
    product by;
    const float *dH;
    float *S, *A, *B;
    float *grad, *through;       /* backward: gradient of h, and the part by way of h U^T */
    int steps, n, u;
} gru_job;

static void gru_forward_samples(void *job, int from, int to, int worker) {
    const gru_job *c = job;
    const int u = c->u, g = 3 * u;
    for (int t = 0; t < c->steps; t++) {
        const float *h = c->S + (size_t)t * c->n * u;
        float *a = c->A + (size_t)t * c->n * g, *b = c->B + (size_t)t * c->n * g;
        float *next = c->S + (size_t)(t + 1) * c->n * u;
        multiply(&c->by, h + (size_t)from * u, b + (size_t)from * g, to - from, worker);
        for (int i = from; i < to; i++) {
            float *rz = a + (size_t)i * g;
            gru_gates(h + (size_t)i * u, rz, rz + 2 * u, b + (size_t)i * g, next + (size_t)i * u, u);
        }
    }
}

void tk_gru_forward_f32(const float *W, const float *U, const float *b,
                        const float *X, float *S, float *A, float *B,
                        int steps, int n, int d, int u) {
    const int g = 3 * u;
    /* the inputs of all steps are known, so their product is one batch */
    tk_linear_forward_batch_f32(W, X, b, NULL, A, steps * n, g, d, TK_ACT_IDENTITY);
    gru_job c = { .S = S, .A = A, .B = B, .steps = steps, .n = n, .u = u };
    if (!product_make(&c.by, U, g, u, 1, steps, n))
        c.by = (product){ .M = U, .k = u, .m = g, .workers = 1 };
    for_samples(&c.by, n, gru_forward_samples, &c);
    product_free(&c.by);
}

static void gru_backward_samples(void *job, int from, int to, int worker) {
    const gru_job *c = job;
    const int u = c->u, g = 3 * u;
    for (int t = c->steps - 1; t >= 0; t--) {
        const float *dh = c->dH + (size_t)t * c->n * u, *h = c->S + (size_t)t * c->n * u;
        float *a = c->A + (size_t)t * c->n * g, *b = c->B + (size_t)t * c->n * g;
        for (int i = from; i < to; i++) {
            const size_t at = (size_t)i * u;
            float *restrict grad = c->grad + at;
            const float *restrict through = c->through + at;
            for (int o = 0; o < u; o++) grad[o] += dh[at + o] + through[o];
            float *ai = a + (size_t)i * g, *bi = b + (size_t)i * g;
            gru_gates_back(h + at, ai, ai + u, ai + 2 * u, bi, bi + u, bi + 2 * u, grad, u);
        }
        if (t) multiply(&c->by, b + (size_t)from * g, c->through + (size_t)from * u, to - from, worker);
    }
}

int tk_gru_backward_f32(const float *U, const float *S, const float *dH,
                        float *A, float *B, int steps, int n, int u) {
    const size_t size = (size_t)n * u;
    gru_job c = { .dH = dH, .S = (float *)S, .A = A, .B = B, .grad = tk_sme_scratch(size),
                  .through = tk_sme_scratch(size), .steps = steps, .n = n, .u = u };
    if (!c.grad || !c.through || !product_make(&c.by, U, 3 * u, u, 0, steps, n)) {
        free(c.grad); free(c.through);
        return 0;
    }
    memset(c.grad, 0, size * sizeof(float));
    memset(c.through, 0, size * sizeof(float));
    for_samples(&c.by, n, gru_backward_samples, &c);
    product_free(&c.by);
    free(c.grad); free(c.through);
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

/* Recurrences over a whole sequence. A step is dense products, so what is gained here
 * is around them: the weights are rearranged once for all steps instead of in each, and
 * the samples of a batch, which never meet, go through the sequence on several cores. */
#include "rnn.h"
#include "conv.h"
#include "pool.h"
#include "sme.h"
#include "internal/linear.h"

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
        tk_sme_matmul(X, p->k, NULL, 0, p->M, Y, n, p->m,
                      p->pack + (size_t)worker * p->k * TK_SME_PANEL);
    else
        tk_linear_forward_batch_f32(p->M, X, NULL, NULL, Y, n, p->m, p->k, TK_ACT_IDENTITY);
}

/* fn(job, from, to, worker) for all samples, `from` to `to` through all steps at once. */
static void for_samples(const product *p, int n, tk_row_fn fn, void *job) {
    if (p->workers > 1) tk_parallel_for_n(n, TK_RNN_SAMPLES, p->workers, fn, job);
    else fn(job, 0, n, 0);
}

/* The weight gradients are summed over this many rows at a time, and what the sum needs
 * is kept for so many rows only. Fewer would make the workers meet more often. */
enum { TK_RNN_ROWS = 512, TK_GRU_ROWS = 256 };
static int steps_at_once(int n, int rows) { return n < rows ? rows / n : 1; }

/* in = [x, h] for the samples `from` to `to` of one step. Only the cores need it so: the
 * unit reads the two where they are. */
static void join(const float *x, const float *h, float *in, int from, int to, int d, int u) {
    for (int i = from; i < to; i++) {
        float *row = in + (size_t)i * (d + u);
        memcpy(row, x + (size_t)i * d, (size_t)d * sizeof *row);
        memcpy(row + d, h + (size_t)i * u, (size_t)u * sizeof *row);
    }
}

typedef struct {
    product by;
    const float *b, *X, *h0;
    float *in, *H;               /* in: one step, NULL on the unit */
    int steps, n, d, u;
} rnn_forward;

static void rnn_forward_samples(void *job, int from, int to, int worker) {
    const rnn_forward *c = job;
    const int d = c->d, u = c->u, k = d + u;
    const float *h = c->h0;
    for (int t = 0; t < c->steps; t++) {
        float *out = c->H + (size_t)t * c->n * u;
        const float *x = c->X + (size_t)t * c->n * d;
        if (c->by.unit)
            tk_sme_matmul(x + (size_t)from * d, d, h + (size_t)from * u, u, c->by.M,
                          out + (size_t)from * u, to - from, u,
                          c->by.pack + (size_t)worker * k * TK_SME_PANEL);
        else {
            join(x, h, c->in, from, to, d, u);
            multiply(&c->by, c->in + (size_t)from * k, out + (size_t)from * u, to - from, worker);
        }
        for (int i = from; i < to; i++) {
            float *restrict row = out + (size_t)i * u;
            for (int o = 0; o < u; o++) row[o] += c->b[o];
            tk_activate(row, u, TK_ACT_TANH);
        }
        h = out;
    }
}

int tk_rnn_forward_f32(const float *W, const float *b, const float *X, const float *h0,
                       float *H, int steps, int n, int d, int u) {
    rnn_forward c = { .b = b, .X = X, .h0 = h0, .H = H, .steps = steps, .n = n, .d = d, .u = u };
    if (!product_make(&c.by, W, u, d + u, 1, steps, n)) return 0;
    const int ok = c.by.unit || (c.in = malloc((size_t)n * (d + u) * sizeof *c.in)) != NULL;
    if (ok) for_samples(&c.by, n, rnn_forward_samples, &c);
    product_free(&c.by);
    free(c.in);
    return ok;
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
    const float *X, *h0, *H, *dH;
    float *dX;
    float *in, *dZ;              /* steps `first` to `last`, for dW; in is NULL on the unit */
    float *din;                  /* dZ W for one step: the gradients of x[t] and of h[t-1] */
    int first, last, n, d, u;
} rnn_backward;

static void rnn_backward_samples(void *job, int from, int to, int worker) {
    const rnn_backward *c = job;
    const int d = c->d, u = c->u, k = d + u;
    const size_t step = (size_t)c->n * u;
    for (int t = c->last - 1; t >= c->first; t--) {
        const float *h = c->H + t * step, *x = c->X + (size_t)t * c->n * d;
        float *z = c->dZ + (t - c->first) * step;
        for (int i = from; i < to; i++) {
            float *later = c->din + (size_t)i * k + d;
            through_tanh(later, c->dH + t * step + (size_t)i * u, h + (size_t)i * u, u);
            memcpy(z + (size_t)i * u, later, (size_t)u * sizeof *z);
        }
        if (c->in)
            join(x, t ? h - step : c->h0, c->in + (size_t)(t - c->first) * c->n * k, from, to, d, u);
        multiply(&c->by, z + (size_t)from * u, c->din + (size_t)from * k, to - from, worker);
        for (int i = from; c->dX && i < to; i++)
            memcpy(c->dX + ((size_t)t * c->n + i) * d, c->din + (size_t)i * k,
                   (size_t)d * sizeof(float));
    }
}

/* dW and db of the steps `first` to `last`, added to those of later steps. */
static void rnn_gradient(const rnn_backward *c, const float *W, float *dW, float *db, int add) {
    const int n = c->n, d = c->d, u = c->u, k = d + u;
    const size_t step = (size_t)n * u;
    const int rows = (c->last - c->first) * n;
    if (c->in) {
        tk_linear_backward_add(W, c->in, c->dZ, c->dZ, dW, db, NULL, rows, u, k,
                               TK_ACT_IDENTITY, add);
        return;
    }
    tk_sme_gradient(c->dZ, c->X + (size_t)c->first * n * d, dW, k, db, rows, u, d, add);
    const int start = c->first == 0;             /* step 0 follows h0, the others H */
    if (start) tk_sme_gradient(c->dZ, c->h0, dW + d, k, NULL, n, u, u, add);
    if (rows > start * n)
        tk_sme_gradient(c->dZ + start * step, c->H + (c->first + start - 1) * step, dW + d, k,
                        NULL, rows - start * n, u, u, add || start);
}

int tk_rnn_backward_f32(const float *W, const float *X, const float *h0, const float *H,
                        const float *dH, float *dW, float *db, float *dX,
                        int steps, int n, int d, int u) {
    const int k = d + u, piece = steps_at_once(n, TK_RNN_ROWS);
    const size_t size = (size_t)n * k, rows = (size_t)least(piece, steps) * n;
    rnn_backward c = { .X = X, .h0 = h0, .H = H, .dH = dH, .dX = dX,
                       .dZ = tk_sme_scratch(rows * u), .din = tk_sme_scratch(size),
                       .n = n, .d = d, .u = u };
    int ok = c.dZ && c.din && product_make(&c.by, W, u, k, 0, steps, n);
    if (ok && !c.by.unit && !(c.in = malloc(rows * k * sizeof *c.in))) {
        product_free(&c.by);
        ok = 0;
    }
    if (ok) {
        memset(c.din, 0, size * sizeof(float));
        for (c.last = steps; c.last > 0; c.last = c.first) {
            c.first = (c.last - 1) / piece * piece;
            for_samples(&c.by, n, rnn_backward_samples, &c);
            rnn_gradient(&c, W, dW, db, c.last < steps);
        }
        product_free(&c.by);
    }
    free(c.in); free(c.dZ); free(c.din);
    return ok;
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
 * state directly, past the gates. a and b receive the gradients of the three gates: what
 * goes on to x and what goes on to h. by_state is the row of M. */
static void gru_gates_back(const float *restrict h, const float *restrict by_state,
                           float *restrict ar, float *restrict az, float *restrict am,
                           float *restrict br, float *restrict bz, float *restrict bm,
                           float *restrict g, int u) {
    for (int o = 0; o < u; o++) {
        const float r = ar[o], z = az[o], m = am[o];
        const float dm = g[o] * (1.0f - z) * (1.0f - m * m);
        const float dz = g[o] * (h[o] - m) * z * (1.0f - z);
        const float dr = dm * by_state[o] * r * (1.0f - r);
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
    float *S, *A, *M;
    float *B;                    /* h U^T of one step; backward: its gradient, steps first..last */
    float *grad, *through;       /* backward: gradient of h, and the part by way of h U^T */
    int first, last, n, u;
} gru_job;

static void gru_forward_samples(void *job, int from, int to, int worker) {
    const gru_job *c = job;
    const int u = c->u, g = 3 * u;
    for (int t = c->first; t < c->last; t++) {
        const float *h = c->S + (size_t)t * c->n * u;
        float *a = c->A + (size_t)t * c->n * g, *m = c->M + (size_t)t * c->n * u;
        float *next = c->S + (size_t)(t + 1) * c->n * u;
        multiply(&c->by, h + (size_t)from * u, c->B + (size_t)from * g, to - from, worker);
        for (int i = from; i < to; i++) {
            const float *b = c->B + (size_t)i * g;
            float *rz = a + (size_t)i * g;
            gru_gates(h + (size_t)i * u, rz, rz + 2 * u, b, next + (size_t)i * u, u);
            memcpy(m + (size_t)i * u, b + 2 * u, (size_t)u * sizeof *m);
        }
    }
}

int tk_gru_forward_f32(const float *W, const float *U, const float *b, const float *X,
                       float *S, float *A, float *M, int steps, int n, int d, int u) {
    const int g = 3 * u;
    gru_job c = { .S = S, .A = A, .M = M, .B = tk_sme_scratch((size_t)n * g),
                  .last = steps, .n = n, .u = u };
    if (!c.B || !product_make(&c.by, U, g, u, 1, steps, n)) { free(c.B); return 0; }
    /* the inputs of all steps are known, so their product is one batch */
    tk_linear_forward_batch_f32(W, X, b, NULL, A, steps * n, g, d, TK_ACT_IDENTITY);
    for_samples(&c.by, n, gru_forward_samples, &c);
    product_free(&c.by);
    free(c.B);
    return 1;
}

static void gru_backward_samples(void *job, int from, int to, int worker) {
    const gru_job *c = job;
    const int u = c->u, g = 3 * u;
    for (int t = c->last - 1; t >= c->first; t--) {
        const size_t step = (size_t)t * c->n * u;
        const float *dh = c->dH + step, *h = c->S + step, *m = c->M + step;
        float *a = c->A + 3 * step, *b = c->B + (size_t)(t - c->first) * c->n * g;
        for (int i = from; i < to; i++) {
            const size_t at = (size_t)i * u;
            float *restrict grad = c->grad + at;
            const float *restrict through = c->through + at;
            for (int o = 0; o < u; o++) grad[o] += dh[at + o] + through[o];
            float *ai = a + (size_t)i * g, *bi = b + (size_t)i * g;
            gru_gates_back(h + at, m + at, ai, ai + u, ai + 2 * u, bi, bi + u, bi + 2 * u, grad, u);
        }
        if (t) multiply(&c->by, b + (size_t)from * g, c->through + (size_t)from * u, to - from, worker);
    }
}

int tk_gru_backward_f32(const float *U, const float *S, const float *dH,
                        float *A, const float *M, float *dU, int steps, int n, int u) {
    const int g = 3 * u, piece = steps_at_once(n, TK_GRU_ROWS);
    const size_t size = (size_t)n * u;
    gru_job c = { .dH = dH, .S = (float *)S, .A = A, .M = (float *)M,
                  .B = tk_sme_scratch((size_t)least(piece, steps) * n * g),
                  .grad = tk_sme_scratch(size), .through = tk_sme_scratch(size), .n = n, .u = u };
    const int ok = c.B && c.grad && c.through && product_make(&c.by, U, g, u, 0, steps, n);
    if (ok) {
        memset(c.grad, 0, size * sizeof(float));
        memset(c.through, 0, size * sizeof(float));
        for (c.last = steps; c.last > 0; c.last = c.first) {
            c.first = (c.last - 1) / piece * piece;
            for_samples(&c.by, n, gru_backward_samples, &c);
            tk_linear_backward_add(U, S + c.first * size, c.B, c.B, dU, NULL, NULL,
                                   (c.last - c.first) * n, g, u, TK_ACT_IDENTITY, c.last < steps);
        }
        product_free(&c.by);
    }
    free(c.B); free(c.grad); free(c.through);
    return ok;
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

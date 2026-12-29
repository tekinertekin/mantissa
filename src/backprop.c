#include "backprop.h"
#include "config.h"
#include "pool.h"
#include <stdlib.h>
#if defined(__aarch64__) && TK_DTYPE == TK_DTYPE_BFLOAT16
#include <arm_neon.h>   /* plain-SGD bf16 fast path in tk_sgd_step */
#endif

/* Backward for output rows [o0, o1): writes each row's dW/db (disjoint, so
 * thread-safe) and, if dxp != NULL, accumulates the input-gradient contribution
 * into dxp. dW row and dx share one pass over the row (wr/dWr sequential). */
static void bwd_range(const tk_scalar_t *restrict W, const tk_scalar_t *restrict x,
                      const float *restrict z, const float *restrict dy,
                      float *restrict dW, float *restrict db, float *restrict dxp,
                      int o0, int o1, int in_dim, tk_activation_t act) {
    for (int o = o0; o < o1; o++) {
        const float dz = dy[o] * tk_act_grad_scalar(z[o], act);
        if (db) db[o] = dz;
        float *restrict dWr = dW + (size_t)o * in_dim;
        if (dxp == NULL || dz == 0.0f) {
            /* Dead row (dz==0, e.g. a killed ReLU) or no dx requested: the dW
             * row is computed identically, but the dx term wr[i]*dz == +/-0 is
             * a no-op (x + +/-0 == x for every IEEE value), so skip the whole
             * narrow W-row read. Bit-identical to the full path. */
            for (int i = 0; i < in_dim; i++) dWr[i] = dz * TK_TO_FLOAT(x[i]);
            continue;
        }
        const tk_scalar_t *restrict wr = W + (size_t)o * in_dim;
        for (int i = 0; i < in_dim; i++) {
            dWr[i] = dz * TK_TO_FLOAT(x[i]);
            dxp[i] += TK_TO_FLOAT(wr[i]) * dz;
        }
    }
}

typedef struct {
    const tk_scalar_t *W, *x;
    const float *z, *dy;
    float *dW, *db, *dx_partials;   /* per-thread dx accumulators (T x in_dim), or NULL */
    int in_dim;
    tk_activation_t act;
} tk_bwd_ctx;

static void bwd_worker(void *p, int o0, int o1, int worker) {
    const tk_bwd_ctx *c = (const tk_bwd_ctx *)p;
    float *dxp = c->dx_partials ? c->dx_partials + (size_t)worker * c->in_dim : NULL;
    bwd_range(c->W, c->x, c->z, c->dy, c->dW, c->db, dxp, o0, o1, c->in_dim, c->act);
}

void tk_linear_backward(const tk_scalar_t *restrict W,
                        const tk_scalar_t *restrict x,
                        const float *restrict z,
                        const float *restrict dy,
                        float *restrict dW,
                        float *restrict db,
                        float *restrict dx,
                        int out_dim, int in_dim,
                        tk_activation_t act) {
    const int T = tk_threads_for((size_t)out_dim * in_dim, TK_MT_FULL_GEMV);

    if (T > 1 && !dx) {                       /* no input gradient: pure row-parallel */
        tk_bwd_ctx c = { W, x, z, dy, dW, db, NULL, in_dim, act };
        tk_parallel_for_n(out_dim, 1, T, bwd_worker, &c);
        return;
    }
    if (T > 1) {                              /* dx is a reduction over rows */
        float *partials = calloc((size_t)T * in_dim, sizeof(float));
        if (partials) {                       /* each worker accumulates privately... */
            tk_bwd_ctx c = { W, x, z, dy, dW, db, partials, in_dim, act };
            tk_parallel_for_n(out_dim, 1, T, bwd_worker, &c);
            for (int i = 0; i < in_dim; i++) {  /* ...then sum the partials into dx */
                float s = 0.0f;
                for (int t = 0; t < T; t++) s += partials[(size_t)t * in_dim + i];
                dx[i] = s;
            }
            free(partials);
            return;
        }                                     /* allocation failed -> serial */
    }

    if (dx) for (int i = 0; i < in_dim; i++) dx[i] = 0.0f;
    bwd_range(W, x, z, dy, dW, db, dx, 0, out_dim, in_dim, act);
}

tk_optim tk_optim_default(float lr) {
    tk_optim o;
    o.lr         = lr;
    o.l1         = TK_USE_L1 ? (float)(TK_L1_LAMBDA) : 0.0f;
    o.l2         = TK_USE_L2 ? (float)(TK_L2_LAMBDA) : 0.0f;
    o.stochastic = TK_USE_STOCHASTIC_ROUNDING;
    return o;
}

/* Stochastic rounding (Gupta et al., 2015, arXiv:1502.02551): a value between two
 * neighbours of the storage grid goes to the upper one with probability equal to its
 * distance from the lower, so E[result] = value.
 *
 * Normal results: the grid is the float32 patterns with k = 23 - TK_MANT_BITS low zeros
 * and, within a binade, value is affine in the pattern. Adding k random bits and
 * dropping the low k is therefore the definition, and a carry into the exponent lands
 * on the first grid point of the next binade. What is left of the pattern, minus the
 * difference of the exponent biases, is the code of the result.
 *
 * Below the smallest normal the grid is uniform with spacing 2^-TK_SUB_SHIFT, and the
 * code is floor(|v| 2^TK_SUB_SHIFT + u). fp4 lives almost entirely there.
 *
 * Written without branches or calls, over blocks, for the compiler to vectorize. Every
 * block has random numbers of its own, so the result does not depend on the number of
 * threads. nan and inf take the ordinary conversion. */
#if TK_MANT_BITS < 23
enum { SR_BLOCK = 1024, SR_LANES = 4 };

/* n random words from SR_LANES xorshift64 generators side by side. */
static void random_words(uint32_t *restrict out, int n, uint64_t seed) {
    uint64_t s[SR_LANES], w[SR_LANES];
    for (int k = 0; k < SR_LANES; k++) s[k] = tk_rng_seed(seed + (uint64_t)k).s;
    for (int i = 0; i < n; i += 2 * SR_LANES) {
        for (int k = 0; k < SR_LANES; k++) {
            uint64_t x = s[k];
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            s[k] = w[k] = x;
        }
        memcpy(out + i, w, sizeof w);
    }
}

typedef struct {
    tk_scalar_t *W;
    const float *dW;
    const tk_optim *opt;
    uint64_t seed;
    int n;
} sr_ctx;

static void sr_block(const sr_ctx *c, int block) {
    const int from = block * SR_BLOCK, n = c->n - from < SR_BLOCK ? c->n - from : SR_BLOCK;
    tk_scalar_t *restrict W = c->W + from;
    const float *restrict dW = c->dW + from;
    const float lr = c->opt->lr, l1 = c->opt->l1, l2 = c->opt->l2;
    const uint32_t sign = (uint32_t)(TK_FROM_FLOAT(-1.0f) ^ TK_FROM_FLOAT(1.0f));
    const uint32_t top = (uint32_t)TK_FROM_FLOAT(INFINITY);   /* or the largest finite */
    const int k = 23 - TK_MANT_BITS;
    uint32_t r[SR_BLOCK];
    float w[SR_BLOCK];
    random_words(r, n, c->seed + (uint64_t)block * SR_LANES);

    uint32_t odd = 0;                            /* any nan or inf? */
    for (int i = 0; i < n; i++) {
        const float v = TK_TO_FLOAT(W[i]);
        const float g = dW[i] + l2 * v + (v > 0.0f ? l1 : v < 0.0f ? -l1 : 0.0f);
        w[i] = v - lr * g;
        odd |= (tk__f2u(w[i]) & 0x7F800000u) == 0x7F800000u;
    }
    for (int i = 0; i < n; i++) {
        const uint32_t bits = tk__f2u(w[i]), mag = bits & 0x7FFFFFFFu;
        uint32_t code = ((mag + (r[i] >> (32 - k))) >> k)
                      - ((uint32_t)(TK_MIN_NORM_BEXP - 1) << TK_MANT_BITS);
#if TK_MIN_NORM_BEXP > 1
        const float a = tk__u2f(mag) * (float)(1u << TK_SUB_SHIFT);
        const int low = mag < (uint32_t)TK_MIN_NORM_BEXP << 23;
        const uint32_t steps = (uint32_t)(int32_t)((low ? a : 0.0f)
                                                   + (float)(r[i] >> 9) * 0x1p-23f);
        code = low ? steps : code;
#endif
        code = code < top ? code : top;
        const tk_scalar_t q = (tk_scalar_t)(code | (bits >> 31 ? sign : 0u));
        W[i] = q;
    }
    for (int i = 0; odd && i < n; i++)
        if (!isfinite(w[i])) W[i] = TK_FROM_FLOAT(w[i]);
}

static void sr_blocks(void *p, int b0, int b1, int worker) {
    (void)worker;
    for (int b = b0; b < b1; b++) sr_block(p, b);
}

static void sr_step(tk_scalar_t *W, const float *dW, int n, const tk_optim *opt, tk_rng *rng) {
    sr_ctx c = { W, dW, opt, tk_rng_u64(rng), n };
    const int blocks = (n + SR_BLOCK - 1) / SR_BLOCK;
    const int T = tk_threads_for((size_t)n * 4, TK_MT_FULL_DENSE);
    if (T > 1) tk_parallel_for_n(blocks, 1, T, sr_blocks, &c);
    else       sr_blocks(&c, 0, blocks, 0);
}
#endif

#if defined(__aarch64__) && TK_DTYPE == TK_DTYPE_BFLOAT16
/* float32x4 -> bf16x4, bit-identical to tk_float_to_bf16 (RNE via +0x7FFF plus
 * the odd bit; NaN quieted by setting bit 22, i.e. bit 6 of the bf16). Verified
 * against the scalar converter over all 2^32 input patterns. */
static inline uint16x4_t tk_bf16_rne_narrow(float32x4_t w) {
    const uint32x4_t x    = vreinterpretq_u32_f32(w);
    const uint32x4_t absx = vandq_u32(x, vdupq_n_u32(0x7FFFFFFFu));
    const uint32x4_t nan  = vcgtq_u32(absx, vdupq_n_u32(0x7F800000u));
    const uint32x4_t odd  = vandq_u32(vshrq_n_u32(x, 16), vdupq_n_u32(1u));
    const uint32x4_t rne  = vaddq_u32(vaddq_u32(x, vdupq_n_u32(0x7FFFu)), odd);
    const uint32x4_t nanv = vorrq_u32(x, vdupq_n_u32(0x00400000u));
    return vshrn_n_u32(vbslq_u32(nan, nanv, rne), 16);
}
#endif

void tk_sgd_step(tk_scalar_t *restrict W, const float *restrict dW,
                 int n, const tk_optim *opt, tk_rng *rng) {
    const float lr = opt->lr, l1 = opt->l1, l2 = opt->l2;
#if TK_MANT_BITS < 23                                    /* else the grid is exact */
    if (opt->stochastic && rng) { sr_step(W, dW, n, opt, rng); return; }
#else
    (void)rng;
#endif
    int i = 0;
#if defined(__aarch64__) && TK_DTYPE == TK_DTYPE_BFLOAT16
    /* Plain-SGD bf16 fast path: the scalar loop pays a tk_float_to_bf16 call
     * per weight (the requantizing store dominates, not the FMA). Widen with a
     * shift, update with a fused vfmsq -- the same single-rounding w - lr*g the
     * scalar fmsub computes -- and narrow in-register: bit-identical
     * trajectories, no call. L1/L2 take the scalar loop below. */
    if (l1 == 0.0f && l2 == 0.0f) {
        const float32x4_t vlr = vdupq_n_f32(lr);
        for (; i + 8 <= n; i += 8) {
            const uint16x8_t h = vld1q_u16(W + i);
            float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
            float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
            w0 = vfmsq_f32(w0, vlr, vld1q_f32(dW + i));
            w1 = vfmsq_f32(w1, vlr, vld1q_f32(dW + i + 4));
            vst1q_u16(W + i, vcombine_u16(tk_bf16_rne_narrow(w0), tk_bf16_rne_narrow(w1)));
        }
    }
#endif
    for (; i < n; i++) {
        float w = TK_TO_FLOAT(W[i]);
        float g = dW[i];
        if (l2 != 0.0f) g += l2 * w;
        if (l1 != 0.0f) g += l1 * (w > 0.0f ? 1.0f : (w < 0.0f ? -1.0f : 0.0f));
        w -= lr * g;
        W[i] = TK_FROM_FLOAT(w);
    }
}

void tk_dropout_forward(float *restrict y, uint8_t *restrict mask,
                        int n, float rate, tk_rng *rng) {
    const float scale = 1.0f / (1.0f - rate);
    tk_rng r = *rng;                                    /* hoist state out of the loop */
    for (int i = 0; i < n; i++) {
        uint8_t keep = tk_rng_f01(&r) >= rate;
        mask[i] = keep;
        y[i]    = keep ? y[i] * scale : 0.0f;
    }
    *rng = r;
}

void tk_dropout_backward(float *restrict dy, const uint8_t *restrict mask,
                         int n, float rate) {
    const float scale = 1.0f / (1.0f - rate);
    for (int i = 0; i < n; i++) dy[i] = mask[i] ? dy[i] * scale : 0.0f;
}

float tk_train_step_f32(float *W, float *bias,
                        const float *x, const float *target,
                        int out_dim, int in_dim,
                        tk_activation_t act, float lr) {
    if (out_dim <= 0) return 0.0f;                      /* empty layer: 0, not NaN */
    const float inv = 1.0f / (float)out_dim;
    float loss = 0.0f;
    for (int o = 0; o < out_dim; o++) {
        float *restrict wr = W + (size_t)o * in_dim;
        /* Four independent accumulators break the loop-carried FP-add dependency
         * so the forward dot pipelines/vectorizes (same recipe as tk_dot). */
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 4 <= in_dim; i += 4) {
            s0 += wr[i + 0] * x[i + 0];
            s1 += wr[i + 1] * x[i + 1];
            s2 += wr[i + 2] * x[i + 2];
            s3 += wr[i + 3] * x[i + 3];
        }
        float z = (bias ? bias[o] : 0.0f) + ((s0 + s1) + (s2 + s3));
        for (; i < in_dim; i++) z += wr[i] * x[i];   /* forward tail */
        float y = tk_act_scalar(z, act);
        float d = y - target[o];
        loss += d * d;
        float dz = 2.0f * d * inv * tk_act_grad_scalar(z, act); /* dL/dz */
        if (dz != 0.0f) {                       /* dead row (e.g. relu z<=0): the
                                                 * update is a no-op; skip the
                                                 * whole read-modify-write pass */
            for (int i = 0; i < in_dim; i++) wr[i] -= lr * dz * x[i];
            if (bias) bias[o] -= lr * dz;
        }
    }
    return loss * inv;
}

/* tk_train_step_f32 plus a pre-update sign probe: counts output rows whose
 * pre-activation z disagrees with the target's sign (target*z <= 0) before the
 * row's update -- the in-epoch mistake signal, read off a z that is computed
 * anyway. Kept a verbatim body copy of tk_train_step_f32 rather than a shared
 * helper: DESIGN.md records that restructuring that function shifts which
 * FMA-contraction variant the compiler picks and moves weight trajectories at
 * some shapes. Bit-identity of the two is pinned by test_backprop.c. */
static float tk__train_step_count_f32(float *W, float *bias,
                                      const float *x, const float *target,
                                      int out_dim, int in_dim,
                                      tk_activation_t act, float lr,
                                      int *mistakes) {
    if (out_dim <= 0) return 0.0f;
    const float inv = 1.0f / (float)out_dim;
    float loss = 0.0f;
    int mist = 0;
    for (int o = 0; o < out_dim; o++) {
        float *restrict wr = W + (size_t)o * in_dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 4 <= in_dim; i += 4) {
            s0 += wr[i + 0] * x[i + 0];
            s1 += wr[i + 1] * x[i + 1];
            s2 += wr[i + 2] * x[i + 2];
            s3 += wr[i + 3] * x[i + 3];
        }
        float z = (bias ? bias[o] : 0.0f) + ((s0 + s1) + (s2 + s3));
        for (; i < in_dim; i++) z += wr[i] * x[i];   /* forward tail */
        if (target[o] * z <= 0.0f) mist++;      /* pre-update linear margin */
        float y = tk_act_scalar(z, act);
        float d = y - target[o];
        loss += d * d;
        float dz = 2.0f * d * inv * tk_act_grad_scalar(z, act);
        if (dz != 0.0f) {
            for (int i = 0; i < in_dim; i++) wr[i] -= lr * dz * x[i];
            if (bias) bias[o] -= lr * dz;
        }
    }
    *mistakes += mist;
    return loss * inv;
}

/* Checked before the first update, so a bad index cannot leave W half-trained. */
static int tk__order_ok(const int32_t *order, int n) {
    int bad = 0;
    if (order) for (int s = 0; s < n; s++) bad |= order[s] < 0 || order[s] >= n;
    return !bad;
}

float tk_train_epoch_order_f32(float *W, float *bias,
                               const float *X, const float *targets,
                               int n_samples, int out_dim, int in_dim,
                               tk_activation_t act, float lr,
                               const int32_t *order, int *mistakes) {
    if (mistakes) *mistakes = 0;
    if (n_samples <= 0) return 0.0f;
    if (!tk__order_ok(order, n_samples)) return NAN;
    double sum = 0.0;                           /* mean over n: f64 keeps it exact */
    for (int s = 0; s < n_samples; s++) {
        const size_t idx = (size_t)(order ? order[s] : s);
        const float *x = X + idx * in_dim;
        const float *t = targets + idx * out_dim;
        /* mistakes==NULL takes the exact tk_train_step_f32 the copy-based epoch
         * runs, so the order path cannot drift from it even in principle. */
        sum += mistakes
             ? tk__train_step_count_f32(W, bias, x, t, out_dim, in_dim, act, lr, mistakes)
             : tk_train_step_f32(W, bias, x, t, out_dim, in_dim, act, lr);
    }
    return (float)(sum / n_samples);
}

float tk_train_epoch_f32(float *W, float *bias,
                         const float *X, const float *targets,
                         int n_samples, int out_dim, int in_dim,
                         tk_activation_t act, float lr) {
    return tk_train_epoch_order_f32(W, bias, X, targets, n_samples,
                                    out_dim, in_dim, act, lr, NULL, NULL);
}

int tk_perceptron_epoch_f32(float *W, float *bias,
                            const float *X, const float *targets,
                            int n_samples, int out_dim, int in_dim,
                            float lr, const int32_t *order) {
    int mistakes = 0;
    if (!tk__order_ok(order, n_samples)) return -1;
    for (int s = 0; s < n_samples; s++) {
        const size_t idx = (size_t)(order ? order[s] : s);
        const float *restrict x = X + idx * in_dim;
        const float *restrict t = targets + idx * out_dim;
        for (int o = 0; o < out_dim; o++) {
            float *restrict wr = W + (size_t)o * in_dim;
            /* same four-accumulator forward dot as tk_train_step_f32 */
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int i = 0;
            for (; i + 4 <= in_dim; i += 4) {
                s0 += wr[i + 0] * x[i + 0];
                s1 += wr[i + 1] * x[i + 1];
                s2 += wr[i + 2] * x[i + 2];
                s3 += wr[i + 3] * x[i + 3];
            }
            float z = (bias ? bias[o] : 0.0f) + ((s0 + s1) + (s2 + s3));
            for (; i < in_dim; i++) z += wr[i] * x[i];
            if (t[o] * z <= 0.0f) {             /* mistake: zero margin counts */
                const float a = lr * t[o];
                for (int j = 0; j < in_dim; j++) wr[j] += a * x[j];
                if (bias) bias[o] += a;
                mistakes++;
            }
        }
    }
    return mistakes;
}

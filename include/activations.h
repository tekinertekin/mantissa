#ifndef MANTISSA_ACTIVATIONS_H
#define MANTISSA_ACTIVATIONS_H

#include <stdint.h>
#include <string.h>
#include "config.h"
#include "tk_export.h"

/* Reinterpret a float's bits (no aliasing violation, no-op at -O2). */
static inline uint32_t tk__act_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* exp and tanh in plain arithmetic, so that loops over them vectorize (libm calls
 * do not): 7 to 8 times faster over a vector. x = n ln2 + r, a degree-7 polynomial
 * for e^r - 1, then the scale 2^n. Checked against float64 over a third of all
 * floats: tanh is within 2.5 ulp, exp as good as expf inside a sigmoid.
 *
 * Returns e^r - 1 and sets *scale to 2^n, for -87 <= x <= 88. */
static inline float tk__expm1_reduced(float x, float *scale) {
    const float shifted = x * 1.44269504f + 12582912.0f;    /* + 1.5 * 2^23: rounds */
    const float n = shifted - 12582912.0f;
    float r = x - n * 0.693145752f;                         /* ln2 in two parts */
    r = r - n * 1.42860677e-6f;
    const uint32_t bits = (tk__act_f2u(shifted) + 127u) << 23;
    memcpy(scale, &bits, 4);
    return r + r * r * (0.5f + r * (0.166666667f + r * (0.0416666667f
             + r * (0.00833333333f + r * (0.00138888889f + r * 0.000198412698f)))));
}
static inline float tk__exp(float x) {
    x = x > 88.0f ? 88.0f : x;                              /* nan stays nan */
    x = x < -87.0f ? -87.0f : x;
    float scale;
    const float p = tk__expm1_reduced(x, &scale);
    return scale + scale * p;
}

/* TK_FAST_MATH trades about 2% of absolute error for a shorter tanh (config.h). */
#if TK_FAST_MATH
static inline float tk__tanh(float x) {
    x = __builtin_fminf(3.0f, __builtin_fmaxf(-3.0f, x));   /* clamp, branchless */
    float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);          /* Pade [3/2] */
}
static inline float tk__sigmoid(float x) { return 0.5f * (tk__tanh(0.5f * x) + 1.0f); }
#else
static inline float tk__tanh(float x) {
    float a = __builtin_fabsf(x), scale;
    a = a > 9.1f ? 9.1f : a;                                /* 1 from there on */
    const float p = tk__expm1_reduced(2.0f * a, &scale);
    const float e = scale * p + (scale - 1.0f);             /* e^2a - 1 */
    return __builtin_copysignf(e / (e + 2.0f), x);
}
static inline float tk__sigmoid(float x) { return 1.0f / (1.0f + tk__exp(-x)); }
#endif

/* GELU tanh-approx (Hendrycks & Gimpel, 2016): 0.5 z (1 + tanh(k(z))),
 * k(z) = sqrt(2/pi) (z + 0.044715 z^3), factored to reuse z^2. One definition
 * so the standalone fn, the inline switch, and the gradient's forward
 * recompute stay bit-identical. */
static inline float tk__gelu_k(float z) {
    return 0.7978845608028654f * z * (1.0f + 0.044715f * z * z);
}
static inline float tk__gelu(float z) {
    return 0.5f * z * (1.0f + tk__tanh(tk__gelu_k(z)));
}

/* relu that keeps nan: fmaxf(nan, 0) is 0, which made a diverged layer look
 * like a dead one and left the loss finite. Every other input gives the same
 * bits, -0 -> +0 included, and it still lowers to one compare and one select. */
static inline float tk__relu(float z) { return z <= 0.0f ? 0.0f : z; }

/* Shared by every layer type this library will feed: perceptron (step/sign),
 * MLP/RNN (relu/tanh/sigmoid), LSTM/GRU gates (sigmoid/tanh), Transformer (gelu). */
typedef enum {
    TK_ACT_IDENTITY = 0,
    TK_ACT_STEP     = 1,   /* 1 if z >= 0 else 0        (Rosenblatt perceptron) */
    TK_ACT_SIGN     = 2,   /* +1 if z >= 0 else -1 */
    TK_ACT_RELU     = 3,   /* max(0, z) */
    TK_ACT_SIGMOID  = 4,   /* 1 / (1 + e^-z) */
    TK_ACT_TANH     = 5,
    TK_ACT_GELU     = 6,   /* tanh approximation (Hendrycks & Gimpel, 2016, arXiv:1606.08415) */
    TK_ACT_COUNT    = 7
} tk_activation_t;

/* Individual functions, so a caller can bind one directly and skip dispatch. */
TK_API float tk_act_identity(float z);
TK_API float tk_act_step(float z);
TK_API float tk_act_sign(float z);
TK_API float tk_act_relu(float z);
TK_API float tk_act_sigmoid(float z);
TK_API float tk_act_tanh(float z);
TK_API float tk_act_gelu(float z);

/* Function-pointer dispatch. Resolve ONCE per layer/vector, then call the
 * pointer in the loop -- this replaces a per-element `switch` (whose jump
 * table is hit on every element) with a single lookup. See docs/DESIGN.md and
 * `make bench` for the measured difference. */
typedef float (*tk_act_fn)(float);
TK_API tk_act_fn tk_act_resolve(tk_activation_t a);

/* Inline switch kept for the per-neuron path (a layer applies the activation
 * out_dim times, not per multiply-add) and as the baseline in the benchmark. */
static inline float tk_act_scalar(float z, tk_activation_t a) {
    switch (a) {
        /* Read the sign bit directly instead of comparing: measured ~40% faster
         * than `z >= 0 ? 1 : 0` in a vectorized loop (see bench). */
        case TK_ACT_STEP:    return 1.0f - (float)(tk__act_f2u(z) >> 31);
        /* copysign lowers to a single bitwise instruction; branchless. */
        case TK_ACT_SIGN:    return __builtin_copysignf(1.0f, z);
        case TK_ACT_RELU:    return tk__relu(z);
        case TK_ACT_SIGMOID: return tk__sigmoid(z);
        case TK_ACT_TANH:    return tk__tanh(z);
        case TK_ACT_GELU:    return tk__gelu(z);
        default:             return z;
    }
}

/* Apply an activation over a contiguous vector in place (resolves once). */
TK_API void tk_activate(float *y, int n, tk_activation_t a);

/* Derivative d(act)/dz at pre-activation z, for back-propagation.
 * step/sign are non-differentiable (gradient 0) and only make sense in a
 * forward-only perceptron. */
static inline float tk_act_grad_scalar(float z, tk_activation_t a) {
    switch (a) {
        case TK_ACT_RELU:    return z <= 0.0f ? 0.0f : 1.0f;   /* nan: 1 */
        case TK_ACT_SIGMOID: { float s = tk__sigmoid(z); return s * (1.0f - s); }
        case TK_ACT_TANH:    { float t = tk__tanh(z); return 1.0f - t * t; }
        case TK_ACT_GELU: {
            const float c = 0.7978845608028654f, a3 = 0.044715f;
            float z2 = z * z;                               /* cache z^2 (FMA-friendly) */
            float u  = tk__gelu_k(z);
            float th = tk__tanh(u);
            float du = c * (1.0f + (3.0f * a3) * z2);
            return 0.5f * (1.0f + th) + 0.5f * z * (1.0f - th * th) * du;
        }
        case TK_ACT_IDENTITY: return 1.0f;
        default:              return 0.0f;   /* step, sign */
    }
}

#endif /* MANTISSA_ACTIVATIONS_H */

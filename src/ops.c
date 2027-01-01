#include "ops.h"
#include "pool.h"
#include "sme.h"
#include <stdlib.h>

/* Two forward-pass ladders live here; they do NOT share a kernel:
 *
 *   narrow API   tk_linear_forward     -> gemv_range      -> tk__dot4 (SIMD)
 *   batch  API   tk_linear_forward_batch -> gemm_range    -> tk__dot4 (SIMD)
 *   float32 API  tk_linear_forward_f32 -> gemv_f32_range / _serial (tk_q loops)
 *
 * tk__dot4 is the register-blocked 4-row kernel: portable scalar fallback plus
 * NEON (f32/bf16/fp16 + a FEAT_BF16 BFMLAL path) and runtime-dispatched AVX2.
 * The f32 ladder deliberately does NOT reuse tk__dot4 or a shared range fn --
 * folding its serial loop into a pooled worker makes pointers escape and
 * de-vectorizes it (~40% slower, measured). See docs/DESIGN.md, "The
 * dot-product loop" and "Optimizations measured and rejected". */

#include "internal/dtype_load.h"

/* FEAT_BF16 BFMLAL kernel. Stays here rather than in the loader header: it is
 * a dot-product kernel, not a narrow read. The loader header has already
 * included arm_neon.h and set TK_HAVE_NEON_BF16 when this is reachable. */
#if defined(TK_HAVE_NEON_BF16) && defined(__clang__)
#define TK_HAVE_BF16_MLAL 1
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

/* FEAT_BF16 (ARMv8.6, Apple M2+, Graviton3+): cached runtime check, same
 * pattern as the AVX2 dispatch — compile unconditionally via the target
 * attribute, call only when the CPU reports the feature. Clang-only: GCC's
 * arm_neon.h gates the bf16 intrinsics on global -march. */
static int tk__cpu_has_bf16(void) {
    static int cached = -1;
    if (cached < 0) {
#if defined(__APPLE__)
        int v = 0; size_t sz = sizeof v;
        cached = (sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &sz, NULL, 0) == 0 && v != 0);
#elif defined(__linux__) && defined(HWCAP2_BF16)
        cached = (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0;
#else
        cached = 0;
#endif
    }
    return cached;
}

/* BFMLALB/BFMLALT: exact f32 FMAs of exact bf16 products, 2 instructions per
 * row per 8 elements (vs 4 widen+FMA). Two accumulator chains per row — a
 * single chain is FMA-latency bound and measures no faster than widen+FMA;
 * split even/odd chains measure ~1.9-2.4x over the depth-4 kernel (M4). */
__attribute__((target("arch=armv8.6-a+bf16")))
static void tk__dot4_bfmlal(const tk_bf16_t *W, int in, const tk_bf16_t *x, float *out) {
    const tk_bf16_t *w0 = W, *w1 = W + in, *w2 = W + 2 * in, *w3 = W + 3 * in;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int i = 0;
    for (; i + 8 <= in; i += 8) {
        bfloat16x8_t xv = vreinterpretq_bf16_u16(vld1q_u16(x + i));
        bfloat16x8_t v0 = vreinterpretq_bf16_u16(vld1q_u16(w0 + i));
        bfloat16x8_t v1 = vreinterpretq_bf16_u16(vld1q_u16(w1 + i));
        bfloat16x8_t v2 = vreinterpretq_bf16_u16(vld1q_u16(w2 + i));
        bfloat16x8_t v3 = vreinterpretq_bf16_u16(vld1q_u16(w3 + i));
        a0 = vbfmlalbq_f32(a0, v0, xv); b0 = vbfmlaltq_f32(b0, v0, xv);
        a1 = vbfmlalbq_f32(a1, v1, xv); b1 = vbfmlaltq_f32(b1, v1, xv);
        a2 = vbfmlalbq_f32(a2, v2, xv); b2 = vbfmlaltq_f32(b2, v2, xv);
        a3 = vbfmlalbq_f32(a3, v3, xv); b3 = vbfmlaltq_f32(b3, v3, xv);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0, b0)), s1 = vaddvq_f32(vaddq_f32(a1, b1));
    float s2 = vaddvq_f32(vaddq_f32(a2, b2)), s3 = vaddvq_f32(vaddq_f32(a3, b3));
    for (; i < in; i++) {
        float xi = tk_bf16_to_float(x[i]);
        s0 += tk_bf16_to_float(w0[i]) * xi; s1 += tk_bf16_to_float(w1[i]) * xi;
        s2 += tk_bf16_to_float(w2[i]) * xi; s3 += tk_bf16_to_float(w3[i]) * xi;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}
#endif /* TK_HAVE_NEON_BF16 && __clang__ */

#if defined(__x86_64__) && (TK_DTYPE == TK_DTYPE_FLOAT32 || TK_DTYPE == TK_DTYPE_BFLOAT16 || TK_DTYPE == TK_DTYPE_FP16)
#include <immintrin.h>
#define TK_HAVE_AVX2 1

/* Runtime CPU dispatch: the AVX2 kernel is compiled unconditionally (via the
 * per-function target attribute) but only *called* when the running CPU has
 * AVX2+FMA, so one portable binary is fast on modern x86 and correct on old
 * chips (and under emulators without AVX). NEON on arm64 needs none of this —
 * it is baseline. */
#if TK_DTYPE != TK_DTYPE_FP16
static int tk__cpu_has_avx2(void) {
    static int cached = -1;
    if (cached < 0) cached = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    return cached;
}
#else
/* F16C adds hardware fp16<->fp32 conversion (VCVTPH2PS). It predates AVX2 (Ivy
 * Bridge / AMD Piledriver) and is present on every AVX2 CPU, but gate on it
 * explicitly so the fp16 kernel is entered only when the convert is guaranteed
 * -- same cached-check pattern as tk__cpu_has_avx2. This is what gives DEFAULT
 * portable x86 builds (no -march / no -mf16c) hardware fp16 conversion; the
 * scalar tk_fp16_to_float software path in dtypes.h stays the fallback on
 * pre-F16C chips. __builtin_cpu_supports is clang/gcc; both are the supported
 * x86 toolchains (MSVC is unsupported, see tk_export.h). */
static int tk__cpu_has_f16c(void) {
    static int cached = -1;
    if (cached < 0) cached = (__builtin_cpu_supports("f16c")
                              && __builtin_cpu_supports("avx2")
                              && __builtin_cpu_supports("fma"));
    return cached;
}
#endif

__attribute__((target("avx2,fma")))
static float tk__hsum256(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

#if TK_DTYPE == TK_DTYPE_BFLOAT16
/* Load 8 bfloat16 as float32: zero-extend u16->u32 and shift into the high half. */
__attribute__((target("avx2,fma")))
static __m256 tk__bf16x8(const tk_bf16_t *p) {
    __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16);
    return _mm256_castsi256_ps(w);
}
#define TK__LD8(p) tk__bf16x8(p)
#elif TK_DTYPE == TK_DTYPE_FLOAT32
#define TK__LD8(p) _mm256_loadu_ps(p)
#endif

/* Four dot products, four weight rows x TWO __m256 FMA accumulator chains
 * (depth-2 per row = 8 chains, 16 elements/iteration). A single chain per row
 * serializes on FMA *latency* (~4 cyc Skylake, ~5 cyc Haswell/Zen; Agner Fog,
 * uops.info) while the two FMA ports (p0/p1) retire 2 FMA/cyc, so a lone chain
 * reaches at most 1/latency of peak. Eight independent chains cover the latency
 * x throughput product (8 Skylake, 10 Haswell/Zen) and keep both ports fed --
 * the exact argument behind the arm64 NEON depth-8 kernel. Weight loads fold
 * into the FMA memory operand (f32), so the eight accumulators + two x-vectors
 * sit well inside the 16 YMM registers. A residual 8-block then a scalar tail. */
#define TK__DOT4_AVX2_BODY(LOAD8)                                             \
    const tk_scalar_t *w0 = W, *w1 = W + in, *w2 = W + 2 * in, *w3 = W + 3 * in; \
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;               \
    __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;                                \
    int i = 0;                                                                \
    for (; i + 16 <= in; i += 16) {                                          \
        __m256 x0 = LOAD8(x + i), x1 = LOAD8(x + i + 8);                      \
        a0 = _mm256_fmadd_ps(LOAD8(w0 + i), x0, a0); b0 = _mm256_fmadd_ps(LOAD8(w0 + i + 8), x1, b0); \
        a1 = _mm256_fmadd_ps(LOAD8(w1 + i), x0, a1); b1 = _mm256_fmadd_ps(LOAD8(w1 + i + 8), x1, b1); \
        a2 = _mm256_fmadd_ps(LOAD8(w2 + i), x0, a2); b2 = _mm256_fmadd_ps(LOAD8(w2 + i + 8), x1, b2); \
        a3 = _mm256_fmadd_ps(LOAD8(w3 + i), x0, a3); b3 = _mm256_fmadd_ps(LOAD8(w3 + i + 8), x1, b3); \
    }                                                                         \
    a0 = _mm256_add_ps(a0, b0); a1 = _mm256_add_ps(a1, b1);                   \
    a2 = _mm256_add_ps(a2, b2); a3 = _mm256_add_ps(a3, b3);                   \
    for (; i + 8 <= in; i += 8) {                                            \
        __m256 xv = LOAD8(x + i);                                            \
        a0 = _mm256_fmadd_ps(LOAD8(w0 + i), xv, a0); a1 = _mm256_fmadd_ps(LOAD8(w1 + i), xv, a1); \
        a2 = _mm256_fmadd_ps(LOAD8(w2 + i), xv, a2); a3 = _mm256_fmadd_ps(LOAD8(w3 + i), xv, a3); \
    }                                                                         \
    float s0 = tk__hsum256(a0), s1 = tk__hsum256(a1);                         \
    float s2 = tk__hsum256(a2), s3 = tk__hsum256(a3);                         \
    for (; i < in; i++) {                                                     \
        float xi = TK_TO_FLOAT(x[i]);                                         \
        s0 += TK_TO_FLOAT(w0[i]) * xi; s1 += TK_TO_FLOAT(w1[i]) * xi;         \
        s2 += TK_TO_FLOAT(w2[i]) * xi; s3 += TK_TO_FLOAT(w3[i]) * xi;         \
    }                                                                         \
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;

#if TK_DTYPE == TK_DTYPE_FP16
/* Load 8 fp16 as float32 with one VCVTPH2PS (F16C) -- IEEE-exact incl.
 * subnormals, the hardware analogue of the scalar tk_fp16_to_float read. */
__attribute__((target("f16c,avx2,fma")))
static __m256 tk__fp16x8(const tk_fp16_t *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}

/* fp16 GEMV kernel: identical 4-row x 2-chain shape, F16C hardware load. */
__attribute__((target("f16c,avx2,fma")))
static void tk__dot4_avx2_fp16(const tk_scalar_t *W, int in, const tk_scalar_t *x, float *out) {
    TK__DOT4_AVX2_BODY(tk__fp16x8)
}
#else
__attribute__((target("avx2,fma")))
static void tk__dot4_avx2(const tk_scalar_t *W, int in, const tk_scalar_t *x, float *out) {
    TK__DOT4_AVX2_BODY(TK__LD8)
}
#undef TK__LD8
#endif
#undef TK__DOT4_AVX2_BODY
#endif /* x86_64 AVX2 */

float tk_dot(const tk_scalar_t *restrict a, const tk_scalar_t *restrict b, int n) {
    /* Four independent accumulators break the loop-carried dependency on the FP
     * adder, letting the CPU pipeline/vectorize the FMAs instead of stalling on
     * each add's latency. The compiler folds mul+add into FMA under
     * -ffp-contract=fast. */
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += TK_TO_FLOAT(a[i + 0]) * TK_TO_FLOAT(b[i + 0]);
        s1 += TK_TO_FLOAT(a[i + 1]) * TK_TO_FLOAT(b[i + 1]);
        s2 += TK_TO_FLOAT(a[i + 2]) * TK_TO_FLOAT(b[i + 2]);
        s3 += TK_TO_FLOAT(a[i + 3]) * TK_TO_FLOAT(b[i + 3]);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += TK_TO_FLOAT(a[i]) * TK_TO_FLOAT(b[i]);
    return s;
}


/* Four dot products (4 consecutive weight rows against the same x) at once.
 * Register blocking: each x element is loaded once and feeds independent FMA
 * chains, so the FP units stay busy and x conversions are shared across rows —
 * a single-row loop can do neither. On arm64, float32/bfloat16/fp16 use
 * explicit NEON kernels with two accumulator chains per row (depth-8); bf16
 * additionally dispatches to a BFMLALB/T kernel on FEAT_BF16 CPUs. x86-64
 * runtime-dispatches AVX2+FMA for float32/bfloat16, and AVX2+F16C for fp16
 * (hardware VCVTPH2PS read) -- all three with two __m256 chains per row. */
static inline void tk__dot4(const tk_scalar_t *restrict W, int in,
                            const tk_scalar_t *restrict x,
                            float *restrict out) {
    const tk_scalar_t *restrict w0 = W, *restrict w1 = W + in,
                       *restrict w2 = W + 2 * in, *restrict w3 = W + 3 * in;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
#if defined(TK_HAVE_NEON_F32) || defined(TK_HAVE_NEON_BF16) || defined(TK_HAVE_NEON_FP16) || defined(TK_HAVE_NEON_F8) || defined(TK_HAVE_NEON_FP4) || defined(TK_HAVE_NEON_T32)
  #if defined(TK_HAVE_BF16_MLAL)
    if (tk__cpu_has_bf16()) { tk__dot4_bfmlal(W, in, x, out); return; }
  #endif
    /* Two accumulator chains per row (depth-8): one chain is bound by FMA
     * latency, not throughput — splitting it measured ~1.6-2x (M4, bf16). */
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (; i + 8 <= in; i += 8) {
        float32x4_t x0 = TK__LD4(x + i), x1 = TK__LD4(x + i + 4);
        a0 = vfmaq_f32(a0, TK__LD4(w0 + i), x0); b0 = vfmaq_f32(b0, TK__LD4(w0 + i + 4), x1);
        a1 = vfmaq_f32(a1, TK__LD4(w1 + i), x0); b1 = vfmaq_f32(b1, TK__LD4(w1 + i + 4), x1);
        a2 = vfmaq_f32(a2, TK__LD4(w2 + i), x0); b2 = vfmaq_f32(b2, TK__LD4(w2 + i + 4), x1);
        a3 = vfmaq_f32(a3, TK__LD4(w3 + i), x0); b3 = vfmaq_f32(b3, TK__LD4(w3 + i + 4), x1);
    }
    s0 = vaddvq_f32(vaddq_f32(a0, b0)); s1 = vaddvq_f32(vaddq_f32(a1, b1));
    s2 = vaddvq_f32(vaddq_f32(a2, b2)); s3 = vaddvq_f32(vaddq_f32(a3, b3));
#elif defined(TK_HAVE_AVX2)
  #if TK_DTYPE == TK_DTYPE_FP16
    if (tk__cpu_has_f16c()) { tk__dot4_avx2_fp16(W, in, x, out); return; }  /* else portable below */
  #else
    if (tk__cpu_has_avx2()) { tk__dot4_avx2(W, in, x, out); return; }  /* else portable below */
  #endif
#endif
    for (; i < in; i++) {
        float xi = TK_TO_FLOAT(x[i]);
        s0 += TK_TO_FLOAT(w0[i]) * xi; s1 += TK_TO_FLOAT(w1[i]) * xi;
        s2 += TK_TO_FLOAT(w2[i]) * xi; s3 += TK_TO_FLOAT(w3[i]) * xi;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

/* Compute output rows [o0, o1) — the unit of work a thread owns (rows are
 * disjoint, so no locking). Uses the 4-row register-blocked kernel internally. */
static void gemv_range(const tk_scalar_t *restrict W, const tk_scalar_t *restrict x,
                       const tk_scalar_t *restrict bias, float *restrict y,
                       int o0, int o1, int in_dim, tk_activation_t act) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        float s[4];
        tk__dot4(W + (size_t)o * in_dim, in_dim, x, s);
        for (int k = 0; k < 4; k++) {
            float z = s[k] + (bias ? TK_TO_FLOAT(bias[o + k]) : 0.0f);
            y[o + k] = tk_act_scalar(z, act);
        }
    }
    if (o < o1 && o1 >= 4) {      /* 1..3 left: redo the last four, store the new */
        float s[4];
        const int st = o1 - 4;
        tk__dot4(W + (size_t)st * in_dim, in_dim, x, s);
        for (; o < o1; o++) {
            float z = s[o - st] + (bias ? TK_TO_FLOAT(bias[o]) : 0.0f);
            y[o] = tk_act_scalar(z, act);
        }
        return;
    }
    for (; o < o1; o++) {
        float z = tk_dot(W + (size_t)o * in_dim, x, in_dim);
        if (bias) z += TK_TO_FLOAT(bias[o]);
        y[o] = tk_act_scalar(z, act);
    }
}

typedef struct {
    const tk_scalar_t *W, *x, *bias;
    float *y;
    int in_dim;
    tk_activation_t act;
} tk_gemv_ctx;

static void gemv_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const tk_gemv_ctx *c = (const tk_gemv_ctx *)p;
    gemv_range(c->W, c->x, c->bias, c->y, o0, o1, c->in_dim, c->act);
}

void tk_linear_forward(const tk_scalar_t *restrict W,
                       const tk_scalar_t *restrict x,
                       const tk_scalar_t *restrict bias,
                       float *restrict y,
                       int out_dim, int in_dim,
                       tk_activation_t act) {
#if TK_DTYPE == TK_DTYPE_BFLOAT16
    if (tk_sme_matvec_bf16(W, x, y, out_dim, in_dim)) {
        for (int o = 0; bias && o < out_dim; o++) y[o] += TK_TO_FLOAT(bias[o]);
        tk_activate(y, out_dim, act);
        return;
    }
#endif
    const int T = tk_threads_for((size_t)out_dim * in_dim, TK_MT_FULL_GEMV);
    if (T > 1) {
        tk_gemv_ctx c = { W, x, bias, y, in_dim, act };
        tk_parallel_for_n(out_dim, 4, T, gemv_worker, &c);   /* split rows across the pool */
    } else {
        gemv_range(W, x, bias, y, 0, out_dim, in_dim, act);
    }
}

/* Batch forward (GEMM): rows [o0,o1) against ALL samples. Sample-inner order
 * keeps the current 4-row W block hot in L1 across the sweep, so W streams
 * from memory once per batch instead of once per sample — the GEMV loop's
 * bandwidth bound amortized over n. Same tk__dot4 kernel; per-row numerics
 * match the single-sample path. */
static void gemm_range(const tk_scalar_t *restrict W, const tk_scalar_t *restrict X,
                       const tk_scalar_t *restrict bias, float *restrict Y,
                       int o0, int o1, int n_samples, int out_dim, int in_dim,
                       tk_activation_t act) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        for (int s = 0; s < n_samples; s++) {
            float r[4];
            tk__dot4(W + (size_t)o * in_dim, in_dim, X + (size_t)s * in_dim, r);
            float *ys = Y + (size_t)s * out_dim + o;
            for (int k = 0; k < 4; k++) {
                float z = r[k] + (bias ? TK_TO_FLOAT(bias[o + k]) : 0.0f);
                ys[k] = tk_act_scalar(z, act);
            }
        }
    }
    if (o < o1 && o1 >= 4) {      /* 1..3 left, as in gemv_range */
        const int st = o1 - 4;
        for (int s = 0; s < n_samples; s++) {
            float r[4];
            tk__dot4(W + (size_t)st * in_dim, in_dim, X + (size_t)s * in_dim, r);
            float *ys = Y + (size_t)s * out_dim;
            for (int k = o; k < o1; k++) {
                float z = r[k - st] + (bias ? TK_TO_FLOAT(bias[k]) : 0.0f);
                ys[k] = tk_act_scalar(z, act);
            }
        }
        return;
    }
    for (; o < o1; o++) {
        for (int s = 0; s < n_samples; s++) {
            float z = tk_dot(W + (size_t)o * in_dim, X + (size_t)s * in_dim, in_dim);
            if (bias) z += TK_TO_FLOAT(bias[o]);
            Y[(size_t)s * out_dim + o] = tk_act_scalar(z, act);
        }
    }
}

typedef struct {
    const tk_scalar_t *W, *X, *bias;
    float *Y;
    int n_samples, out_dim, in_dim;
    tk_activation_t act;
} tk_gemm_ctx;

static void gemm_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const tk_gemm_ctx *c = (const tk_gemm_ctx *)p;
    gemm_range(c->W, c->X, c->bias, c->Y, o0, o1,
               c->n_samples, c->out_dim, c->in_dim, c->act);
}

void tk_linear_forward_batch(const tk_scalar_t *restrict W,
                             const tk_scalar_t *restrict X,
                             const tk_scalar_t *restrict bias,
                             float *restrict Y,
                             int n_samples, int out_dim, int in_dim,
                             tk_activation_t act) {
    if (n_samples <= 0) return;
    const int T = tk_threads_for((size_t)n_samples * out_dim * in_dim, TK_MT_FULL_DENSE);
    if (T > 1) {
        tk_gemm_ctx c = { W, X, bias, Y, n_samples, out_dim, in_dim, act };
        tk_parallel_for_n(out_dim, 4, T, gemm_worker, &c);   /* threads own row ranges */
        return;
    }
    gemm_range(W, X, bias, Y, 0, out_dim, n_samples, out_dim, in_dim, act);
}

/* Quantize a float through the active storage type (round-trip), so the f32
 * API reproduces that type's precision on plain-float inputs. */
static inline float tk_q(float v) { return TK_TO_FLOAT(TK_FROM_FLOAT(v)); }

/* One E8M0 scale per TK_BLOCK elements, chosen from the block's peak magnitude,
 * then the elements are stored divided by it. A short trailing block is scaled
 * on the elements it has. tekin8 and fp4 cannot store nan, so a block holding a
 * nan or inf says so through its scale and the outputs using it are non-finite. */
void tk_quantize_blocked(const float *restrict src, tk_scalar_t *restrict dst,
                         uint8_t *restrict scales, int n) {
    for (int b0 = 0; b0 < n; b0 += TK_BLOCK) {
        int len = (n - b0 < TK_BLOCK) ? n - b0 : TK_BLOCK;
        float amax = 0.0f;
        for (int i = 0; i < len; i++) {
            float a = src[b0 + i] < 0.0f ? -src[b0 + i] : src[b0 + i];
            if (a > amax || isnan(a)) amax = a;    /* nan sticks */
        }
        uint8_t sb = tk_e8m0_from_amax(amax);
        float inv = 1.0f / tk_e8m0_to_float(sb);   /* exact: a power of two */
        scales[b0 / TK_BLOCK] = sb;
        for (int i = 0; i < len; i++)
            tk_packed_set(dst, b0 + i, TK_FROM_FLOAT(src[b0 + i] * inv));
    }
}

/* Accumulate each block in the elements' own units, then apply the two scales
 * once for the whole block. Keeping the scale out of the inner loop is the
 * point: it stays a plain dot product over TK_BLOCK values. */
/* Four rows at once over block-scaled operands: the same register blocking as
 * tk__dot4, wrapped in a loop over blocks so each block's two scales are applied
 * once to its finished partial sum. TK_BLOCK is a multiple of 8, so the depth-8
 * body divides it exactly and the scale never enters the inner loop. */
static inline void tk__dot4_blocked(const tk_scalar_t *restrict W, int in,
                                    const uint8_t *restrict ws, int nb,
                                    const tk_scalar_t *restrict x,
                                    const uint8_t *restrict xs,
                                    float *restrict out) {
    const size_t row = TK_PACKED_BYTES(in);
    const tk_scalar_t *restrict w0 = W, *restrict w1 = W + row,
                       *restrict w2 = W + 2 * row, *restrict w3 = W + 3 * row;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(TK__LD4)
    float32x4_t T0 = vdupq_n_f32(0), T1 = T0, T2 = T0, T3 = T0;
#endif
    for (int b = 0, b0 = 0; b0 < in; b++, b0 += TK_BLOCK) {
        int len = (in - b0 < TK_BLOCK) ? in - b0 : TK_BLOCK;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
#if defined(TK__LD4)
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        float32x4_t c0 = a0, c1 = a0, c2 = a0, c3 = a0;
        for (; i + 8 <= len; i += 8) {
            const int k = b0 + i;
            float32x4_t x0 = TK__LD4_AT(x, k), x1 = TK__LD4_AT(x, k + 4);
            a0 = vfmaq_f32(a0, TK__LD4_AT(w0, k), x0); c0 = vfmaq_f32(c0, TK__LD4_AT(w0, k + 4), x1);
            a1 = vfmaq_f32(a1, TK__LD4_AT(w1, k), x0); c1 = vfmaq_f32(c1, TK__LD4_AT(w1, k + 4), x1);
            a2 = vfmaq_f32(a2, TK__LD4_AT(w2, k), x0); c2 = vfmaq_f32(c2, TK__LD4_AT(w2, k + 4), x1);
            a3 = vfmaq_f32(a3, TK__LD4_AT(w3, k), x0); c3 = vfmaq_f32(c3, TK__LD4_AT(w3, k + 4), x1);
        }
#endif
        for (; i < len; i++) {
            float xi = TK_TO_FLOAT(tk_packed_get(x, b0 + i));
            s0 += TK_TO_FLOAT(tk_packed_get(w0, b0 + i)) * xi;
            s1 += TK_TO_FLOAT(tk_packed_get(w1, b0 + i)) * xi;
            s2 += TK_TO_FLOAT(tk_packed_get(w2, b0 + i)) * xi;
            s3 += TK_TO_FLOAT(tk_packed_get(w3, b0 + i)) * xi;
        }
        const float sx = tk_e8m0_to_float(xs[b]);
        const float g0 = tk_e8m0_to_float(ws[b]) * sx;
        const float g1 = tk_e8m0_to_float(ws[nb + b]) * sx;
        const float g2 = tk_e8m0_to_float(ws[2 * nb + b]) * sx;
        const float g3 = tk_e8m0_to_float(ws[3 * nb + b]) * sx;
#if defined(TK__LD4)
        /* Scale the block's vector accumulator and keep accumulating in vector
         * form. Reducing per block instead would put a horizontal add in the
         * inner loop -- 64 of them per row at in=2048, against one for the flat
         * kernel, and that alone cost ~1.9x. */
        T0 = vfmaq_n_f32(T0, vaddq_f32(a0, c0), g0);
        T1 = vfmaq_n_f32(T1, vaddq_f32(a1, c1), g1);
        T2 = vfmaq_n_f32(T2, vaddq_f32(a2, c2), g2);
        T3 = vfmaq_n_f32(T3, vaddq_f32(a3, c3), g3);
#endif
        t0 += s0 * g0; t1 += s1 * g1; t2 += s2 * g2; t3 += s3 * g3;
    }
#if defined(TK__LD4)
    t0 += vaddvq_f32(T0); t1 += vaddvq_f32(T1);
    t2 += vaddvq_f32(T2); t3 += vaddvq_f32(T3);
#endif
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

static float tk__dot_blocked(const tk_scalar_t *restrict w, const uint8_t *restrict ws,
                             const tk_scalar_t *restrict x, const uint8_t *restrict xs,
                             int n) {
    float total = 0.0f;
    for (int b0 = 0; b0 < n; b0 += TK_BLOCK) {
        int len = (n - b0 < TK_BLOCK) ? n - b0 : TK_BLOCK;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 4 <= len; i += 4) {
            s0 += TK_TO_FLOAT(tk_packed_get(w, b0+i+0)) * TK_TO_FLOAT(tk_packed_get(x, b0+i+0));
            s1 += TK_TO_FLOAT(tk_packed_get(w, b0+i+1)) * TK_TO_FLOAT(tk_packed_get(x, b0+i+1));
            s2 += TK_TO_FLOAT(tk_packed_get(w, b0+i+2)) * TK_TO_FLOAT(tk_packed_get(x, b0+i+2));
            s3 += TK_TO_FLOAT(tk_packed_get(w, b0+i+3)) * TK_TO_FLOAT(tk_packed_get(x, b0+i+3));
        }
        float s = (s0 + s1) + (s2 + s3);
        for (; i < len; i++)
            s += TK_TO_FLOAT(tk_packed_get(w, b0+i)) * TK_TO_FLOAT(tk_packed_get(x, b0+i));
        total += s * tk_e8m0_to_float(ws[b0 / TK_BLOCK]) * tk_e8m0_to_float(xs[b0 / TK_BLOCK]);
    }
    return total;
}

typedef struct {
    const tk_scalar_t *W, *x;
    const uint8_t *ws, *xs;
    const float *bias;
    float *y;
    int in_dim;
    tk_activation_t act;
} tk_blocked_ctx;

/* Output rows [o0, o1); leftover rows as in gemv_range, except for fp4, where
 * unpacking four rows costs more than one or two single-row dots. */
static void blocked_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const tk_blocked_ctx *c = (const tk_blocked_ctx *)p;
    const int in = c->in_dim, nb = (in + TK_BLOCK - 1) / TK_BLOCK;
    const size_t row = TK_PACKED_BYTES(in);       /* a row never starts mid-byte */
    const int in4 = (o1 >= 4 && TK_ELEMS_PER_BYTE == 1) ? o1
                                                        : o0 + (o1 - o0) / 4 * 4;
    int o = o0;
    for (; o < in4; o += 4) {
        const int st = (o + 4 <= o1) ? o : o1 - 4;
        float s[4];
        tk__dot4_blocked(c->W + (size_t)st * row, in, c->ws + (size_t)st * nb, nb,
                         c->x, c->xs, s);
        for (int k = o - st; k < 4; k++) {
            const float z = s[k] + (c->bias ? c->bias[st + k] : 0.0f);
            c->y[st + k] = tk_act_scalar(z, c->act);
        }
    }
    for (; o < o1; o++) {
        float z = tk__dot_blocked(c->W + (size_t)o * row, c->ws + (size_t)o * nb,
                                  c->x, c->xs, in);
        if (c->bias) z += c->bias[o];
        c->y[o] = tk_act_scalar(z, c->act);
    }
}

void tk_linear_forward_blocked(const tk_scalar_t *restrict W,
                               const uint8_t *restrict W_scales,
                               const tk_scalar_t *restrict x,
                               const uint8_t *restrict x_scales,
                               const float *restrict bias,
                               float *restrict y,
                               int out_dim, int in_dim,
                               tk_activation_t act) {
    if (out_dim <= 0) return;
    tk_blocked_ctx c = { W, x, W_scales, x_scales, bias, y, in_dim, act };
    const int T = tk_threads_for((size_t)out_dim * in_dim, TK_MT_FULL_GEMV);
    if (T > 1) tk_parallel_for_n(out_dim, 4, T, blocked_worker, &c);
    else       blocked_worker(&c, 0, out_dim, 0);
}

/* Squared error of a row stored in units of s. Long rows are sampled to stay cheap, and
 * then the peak counts on its own: it is what clips first, or becomes inf where the
 * type has one, and the sample may step over it. */
static float row_error(const float *w, int n, float s, float amax) {
    const int step = n / 4096 + 1;
    const float inv = 1.0f / s;
    float e = 0.0f;
    for (int i = 0; i < n; i += step) {
        const float d = tk_q(w[i] * inv) * s - w[i];
        e += d * d;
    }
    const float top = tk_q(amax * inv) * s - amax;
    return step == 1 ? e : e * (float)step + top * top;
}

/* The peak of a row lands on TK_MAX_MAG, or beyond it where clipping the few largest
 * weights costs less than the finer grid saves on the others (only fp4 has so few
 * levels that this happens; the search is short enough to run for every type). */
static float row_scale(const float *w, int n) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) {
        const float a = w[i] < 0.0f ? -w[i] : w[i];
        if (a > amax || isnan(a)) amax = a;
    }
    if (!TK_BLOCK_SCALED || amax == 0.0f) return 1.0f;
    if (!(amax <= 3.4028235e38f)) return amax;               /* nan or inf shows */
    float best = amax / TK_MAX_MAG;
    if (best < 1.0e-37f) return 1.0e-37f;                    /* 1/s must be finite */
    float least = row_error(w, n, best, amax);
    for (float over = 1.05f; over < 3.5f; over *= 1.05f) {
        const float s = amax / (TK_MAX_MAG * over), e = row_error(w, n, s, amax);
        if (s >= 1.0e-37f && e < least) { least = e; best = s; }
    }
    return best;
}

void tk_quantize_rows(const float *restrict src, tk_scalar_t *restrict dst,
                      float *restrict scales, int rows, int n) {
    const size_t row = TK_PACKED_BYTES(n);
    for (int r = 0; r < rows; r++) {
        const float *w = src + (size_t)r * n;
        const float s = scales[r] = row_scale(w, n), inv = 1.0f / s;
        for (int i = 0; i < n; i++)
            tk_packed_set(dst + r * row, i, TK_FROM_FLOAT(w[i] * inv));
    }
}

typedef struct {
    const tk_scalar_t *W;
    const float *scales, *x, *bias;
    float *y;
    int in_dim;
    tk_activation_t act;
} tk_rows_ctx;

static float row_dot(const tk_scalar_t *restrict w, const float *restrict x, int n) {
    float s = 0.0f;
    int i = 0;
#if defined(TK__LD4)
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (; i + 16 <= n; i += 16) {
        a = vfmaq_f32(a, TK__LD4_AT(w, i), vld1q_f32(x + i));
        b = vfmaq_f32(b, TK__LD4_AT(w, i + 4), vld1q_f32(x + i + 4));
        c = vfmaq_f32(c, TK__LD4_AT(w, i + 8), vld1q_f32(x + i + 8));
        d = vfmaq_f32(d, TK__LD4_AT(w, i + 12), vld1q_f32(x + i + 12));
    }
    s = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
#else
    float sum[16] = { 0.0f };                    /* lanes the compiler can vectorize */
    for (; i + 16 <= n; i += 16)
        for (int k = 0; k < 16; k++)
            sum[k] += TK_TO_FLOAT(tk_packed_get(w, i + k)) * x[i + k];
    for (int k = 0; k < 16; k++) s += sum[k];
#endif
    for (; i < n; i++) s += TK_TO_FLOAT(tk_packed_get(w, i)) * x[i];
    return s;
}

static void rows_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const tk_rows_ctx *c = p;
    const size_t row = TK_PACKED_BYTES(c->in_dim);
    for (int o = o0; o < o1; o++) {
        const float z = c->scales[o] * row_dot(c->W + o * row, c->x, c->in_dim);
        c->y[o] = tk_act_scalar(z + (c->bias ? c->bias[o] : 0.0f), c->act);
    }
}

void tk_linear_forward_rows(const tk_scalar_t *restrict W, const float *restrict scales,
                            const float *restrict x, const float *restrict bias,
                            float *restrict y, int out_dim, int in_dim,
                            tk_activation_t act) {
    if (out_dim <= 0) return;
    tk_rows_ctx c = { W, scales, x, bias, y, in_dim, act };
    const int T = tk_threads_for((size_t)out_dim * in_dim, TK_MT_FULL_GEMV);
    if (T > 1) tk_parallel_for_n(out_dim, 1, T, rows_worker, &c);
    else       rows_worker(&c, 0, out_dim, 0);
}

void tk_quantize(const float *restrict src, tk_scalar_t *restrict dst, int n) {
    for (int i = 0; i < n; i++) dst[i] = TK_FROM_FLOAT(src[i]);
}

/* Serial f32-API forward. Kept in its own function, deliberately free of the
 * pool-dispatch call: routing the multithread branch's W/x/y pointers into an
 * external pool worker in the same function makes them escape, which defeats
 * the compiler's no-alias analysis and de-vectorizes THIS loop (~40% slower,
 * measured). Isolating the serial loop here restores its auto-vectorized
 * codegen while the wrapper below still gets to thread.
 *
 * Quantizes x once up front (x is read out_dim times, so this removes the
 * x-side round-trip from the hot loop); W is quantized inline because it
 * arrives as float. Falls back to inline x-quantization if scratch can't be
 * allocated. */
static void tk_linear_forward_f32_serial(const float *restrict W,
                                         const float *restrict x,
                                         const float *restrict bias,
                                         float *restrict y,
                                         int out_dim, int in_dim,
                                         tk_activation_t act) {
    float *xq = (float *)malloc((size_t)in_dim * sizeof(float));
    if (xq) for (int i = 0; i < in_dim; i++) xq[i] = tk_q(x[i]);

    for (int o = 0; o < out_dim; o++) {
        const float *restrict wr = W + (size_t)o * in_dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        if (xq) {
            for (; i + 4 <= in_dim; i += 4) {
                s0 += tk_q(wr[i + 0]) * xq[i + 0];
                s1 += tk_q(wr[i + 1]) * xq[i + 1];
                s2 += tk_q(wr[i + 2]) * xq[i + 2];
                s3 += tk_q(wr[i + 3]) * xq[i + 3];
            }
            for (; i < in_dim; i++) s0 += tk_q(wr[i]) * xq[i];
        } else {
            for (; i < in_dim; i++) s0 += tk_q(wr[i]) * tk_q(x[i]);
        }
        float z = (s0 + s1) + (s2 + s3);
        if (bias) z += tk_q(bias[o]);
        y[o] = tk_act_scalar(z, act);
    }
    free(xq);
}

/* Output rows [o0, o1) for the pooled path; xq is pre-quantized and shared
 * read-only across workers, W is quantized inline. Rows are disjoint. */
static void gemv_f32_range(const float *restrict W, const float *restrict xq,
                           const float *restrict bias, float *restrict y,
                           int o0, int o1, int in_dim, tk_activation_t act) {
    for (int o = o0; o < o1; o++) {
        const float *restrict wr = W + (size_t)o * in_dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 4 <= in_dim; i += 4) {
            s0 += tk_q(wr[i + 0]) * xq[i + 0];
            s1 += tk_q(wr[i + 1]) * xq[i + 1];
            s2 += tk_q(wr[i + 2]) * xq[i + 2];
            s3 += tk_q(wr[i + 3]) * xq[i + 3];
        }
        for (; i < in_dim; i++) s0 += tk_q(wr[i]) * xq[i];
        float z = (s0 + s1) + (s2 + s3);
        if (bias) z += tk_q(bias[o]);
        y[o] = tk_act_scalar(z, act);
    }
}

typedef struct {
    const float *W, *xq, *bias;
    float *y;
    int in_dim;
    tk_activation_t act;
} tk_gemv_f32_ctx;

static void gemv_f32_worker(void *p, int o0, int o1, int worker) {
    (void)worker;
    const tk_gemv_f32_ctx *c = (const tk_gemv_f32_ctx *)p;
    gemv_f32_range(c->W, c->xq, c->bias, c->y, o0, o1, c->in_dim, c->act);
}

void tk_linear_forward_f32(const float *restrict W,
                           const float *restrict x,
                           const float *restrict bias,
                           float *restrict y,
                           int out_dim, int in_dim,
                           tk_activation_t act) {
    /* Rows are independent (disjoint y[o]), so threading changes no per-row
     * numerics -- results are bit-identical to the serial path. Threshold and
     * dispatch mirror tk_linear_forward; on the serial/small-layer path we call
     * the isolated serial routine to keep its auto-vectorized codegen. */
    const int T = tk_threads_for((size_t)out_dim * in_dim, TK_MT_FULL_GEMV);
    if (T > 1) {
        float *xq = (float *)malloc((size_t)in_dim * sizeof(float));
        if (xq) {
            for (int i = 0; i < in_dim; i++) xq[i] = tk_q(x[i]);
            tk_gemv_f32_ctx c = { W, xq, bias, y, in_dim, act };
            tk_parallel_for_n(out_dim, 1, T, gemv_f32_worker, &c);
            free(xq);
            return;
        }
    }
    tk_linear_forward_f32_serial(W, x, bias, y, out_dim, in_dim, act);
}

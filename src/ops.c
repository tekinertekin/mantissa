#include "ops.h"
#include "pool.h"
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

#if defined(__aarch64__)
#include <arm_neon.h>
#if TK_DTYPE == TK_DTYPE_FLOAT32
#define TK_HAVE_NEON_F32 1
#elif TK_DTYPE == TK_DTYPE_BFLOAT16
#define TK_HAVE_NEON_BF16 1
/* Load 4 bfloat16 as float32: widen u16->u32 and shift the bits into the high
 * half — bf16 is exactly the top 16 bits of a float32, so this is the conversion. */
static inline float32x4_t tk__bf16x4(const tk_bf16_t *p) {
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
}

#if defined(__clang__)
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
#endif /* __clang__ */
#elif TK_DTYPE == TK_DTYPE_FP16
#define TK_HAVE_NEON_FP16 1
/* Load 4 fp16 as float32: a single FCVTL (base A64) per vector — IEEE-exact,
 * including subnormals, same contract as the scalar FCVT read path. */
static inline float32x4_t tk__fp16x4(const tk_fp16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}
#elif TK_DTYPE == TK_DTYPE_TEKIN32
#define TK_HAVE_NEON_T32 1
/* Load 4 tekin32 as float32, lane-for-lane the same arithmetic as
 * tk_t32_to_float. tekin32 is 1-7-24, so against float32's 1-8-23 the mantissa
 * loses one bit and the exponent bias moves 63 -> 127.
 *
 * The normal case needs no reassembly: leave tekin32's own exponent sitting in
 * the float32 exponent field and correct the bias with a single multiply by
 * 2^64, exactly as the tekin8 read scales by 2^247. 1.fm * 2^(e-127) * 2^64 is
 * 1.fm * 2^(e-63), and e <= 126 keeps every product normal, so the multiply is
 * exact and cannot underflow. Zero falls out of the same expression as a signed
 * zero, which matters because padded tails and sparse weights hit it often.
 *
 * The mantissa is added to the exponent field rather than or-ed into it so that
 * a round-half-to-even tie carrying out of bit 23 increments the exponent for
 * free -- the scalar read spends an `if (fm == 0x800000u)` on that case.
 *
 * Two selects remain for the encodings the multiply cannot reach: subnormals
 * (m * 2^-86, where dropping a mantissa bit would be lossy) and inf/nan. Both
 * are branchless, since a data-dependent branch would mispredict on any tensor
 * that mixes them in. Bit-identical to the scalar read -- see
 * tests/test_simd.c, which sweeps every exponent against a mantissa corpus. */
static inline float32x4_t tk__t32x4(const tk_t32_t *p) {
    const uint32x4_t zero = vdupq_n_u32(0u);
    const uint32x4_t v    = vld1q_u32(p);
    const uint32x4_t s    = vandq_u32(v, vdupq_n_u32(0x80000000u));
    const uint32x4_t m    = vandq_u32(v, vdupq_n_u32(0x00FFFFFFu));
    const uint32x4_t e    = vandq_u32(vshrq_n_u32(v, 24), vdupq_n_u32(0x7Fu));
    const uint32x4_t mnz  = vmvnq_u32(vceqq_u32(m, zero));

    /* 24 -> 23 mantissa bits, RNE: the dropped bit is the whole remainder, so a
     * tie rounds up only when the kept low bit is odd. */
    uint32x4_t fm = vshrq_n_u32(m, 1);
    fm = vaddq_u32(fm, vandq_u32(vandq_u32(m, fm), vdupq_n_u32(1u)));

    /* v >> 1 slides the 7-bit exponent from bits 24-30 down to bits 23-29. */
    const uint32x4_t ef = vandq_u32(vshrq_n_u32(v, 1), vdupq_n_u32(0x7Fu << 23));
    const float32x4_t r = vmulq_f32(
        vreinterpretq_f32_u32(vorrq_u32(s, vaddq_u32(ef, fm))),
        vreinterpretq_f32_u32(vdupq_n_u32(191u << 23)));          /* 2^64 */

    /* e == 0, m != 0: subnormal, exactly m * 2^-86. */
    const float32x4_t sub = vmulq_f32(vcvtq_f32_u32(m),
                                      vdupq_n_f32(1.2924697071141057e-26f));
    uint32x4_t out = vbslq_u32(vandq_u32(vceqq_u32(e, zero), mnz),
                               vorrq_u32(s, vreinterpretq_u32_f32(sub)),
                               vreinterpretq_u32_f32(r));

    /* e == 0x7F: inf, or a quiet nan with no payload, matching the scalar read. */
    out = vbslq_u32(vceqq_u32(e, vdupq_n_u32(0x7Fu)),
                    vorrq_u32(s, vorrq_u32(vdupq_n_u32(0x7F800000u),
                                           vandq_u32(vdupq_n_u32(0x00400000u), mnz))),
                    out);
    return vreinterpretq_f32_u32(out);
}
#elif TK_DTYPE == TK_DTYPE_TEKIN8
#define TK_HAVE_NEON_F8 1
/* Load 4 tekin8 as float32, lane-for-lane the same arithmetic as
 * tk_f8_to_float: place the sign at bit 31, the exponent+mantissa at bit 20,
 * then scale by 2^(254-7) to correct the exponent bias. E4M3 has no inf/nan,
 * so there is nothing to special-case and the whole read is four instructions
 * of shifts and a multiply. Bit-identical to the scalar read over all 256
 * patterns in every lane. */
static inline float32x4_t tk__f8x4(const tk_f8_t *p) {
    uint32_t four;
    memcpy(&four, p, 4);
    uint32x4_t v = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(four)))));
    uint32x4_t bits = vorrq_u32(vshlq_n_u32(vandq_u32(v, vdupq_n_u32(0x80u)), 24),
                                vshlq_n_u32(vandq_u32(v, vdupq_n_u32(0x7Fu)), 20));
    return vmulq_f32(vreinterpretq_f32_u32(bits),
                     vreinterpretq_f32_u32(vdupq_n_u32(247u << 23)));
}
#elif TK_DTYPE == TK_DTYPE_FP4_E2M1
#define TK_HAVE_NEON_FP4 1
/* Load 4 E2M1 as float32 through two vector table lookups. All sixteen E2M1
 * values have a zero low half as float32 (0.5 is 0x3F000000, -6 is 0xC0C00000),
 * so each one is (hi << 24) | (lo << 16) for a pair of bytes drawn from
 * 16-entry tables -- exactly the width TBL indexes, which the 256-entry E5M2
 * table could not offer. */
/* Four packed E2M1 from two bytes. The nibbles are spread one per lane -- each
 * byte duplicated, then a per-lane shift of 0 or 4 selects low or high -- and
 * from there it is the same pair of TBL lookups as the unpacked read. */
static inline float32x4_t tk__fp4x4_packed(const tk_fp4_t *p) {
    static const uint8_t hi_tbl[16] = {0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
                                       0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};
    static const uint8_t lo_tbl[16] = {0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
                                       0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0};
    static const int8_t shifts[8] = {0, -4, 0, -4, 0, -4, 0, -4};
    uint16_t two;
    memcpy(&two, p, 2);
    uint8x8_t b = vreinterpret_u8_u16(vdup_n_u16(two));
    uint8x8_t dup = vzip1_u8(b, b);                       /* b0,b0,b1,b1,... */
    uint8x8_t nib = vand_u8(vshl_u8(dup, vld1_s8(shifts)), vdup_n_u8(15));
    uint8x16_t idx = vcombine_u8(nib, nib);
    uint8x16_t hi = vqtbl1q_u8(vld1q_u8(hi_tbl), idx);
    uint8x16_t lo = vqtbl1q_u8(vld1q_u8(lo_tbl), idx);
    uint32x4_t hw = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(hi))));
    uint32x4_t lw = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(lo))));
    return vreinterpretq_f32_u32(vorrq_u32(vshlq_n_u32(hw, 24), vshlq_n_u32(lw, 16)));
}

static inline float32x4_t tk__fp4x4(const tk_fp4_t *p) {
    static const uint8_t hi_tbl[16] = {0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
                                       0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};
    static const uint8_t lo_tbl[16] = {0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
                                       0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0};
    uint32_t four;
    memcpy(&four, p, 4);
    uint8x16_t idx = vandq_u8(vreinterpretq_u8_u32(vdupq_n_u32(four)), vdupq_n_u8(15));
    uint8x16_t hi = vqtbl1q_u8(vld1q_u8(hi_tbl), idx);
    uint8x16_t lo = vqtbl1q_u8(vld1q_u8(lo_tbl), idx);
    uint32x4_t hw = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(hi))));
    uint32x4_t lw = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(lo))));
    return vreinterpretq_f32_u32(vorrq_u32(vshlq_n_u32(hw, 24), vshlq_n_u32(lw, 16)));
}
#endif /* TK_DTYPE, within __aarch64__ */

#elif defined(__x86_64__) && (TK_DTYPE == TK_DTYPE_FLOAT32 || TK_DTYPE == TK_DTYPE_BFLOAT16 || TK_DTYPE == TK_DTYPE_FP16)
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
#endif /* arch dispatch */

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

/* The per-dtype vector loader, shared by the flat and block-scaled kernels.
 * Defined once at file scope so both use the same read. */
#if defined(TK_HAVE_NEON_F32)
  #define TK__LD4(p) vld1q_f32(p)
#elif defined(TK_HAVE_NEON_BF16)
  #define TK__LD4(p) tk__bf16x4(p)         /* load + widen */
#elif defined(TK_HAVE_NEON_F8)
  #define TK__LD4(p) tk__f8x4(p)           /* load + shift + scale */
#elif defined(TK_HAVE_NEON_FP4)
  #define TK__LD4(p) tk__fp4x4(p)          /* two TBL lookups + combine */
#elif defined(TK_HAVE_NEON_FP16)
  #define TK__LD4(p) tk__fp16x4(p)         /* load + FCVTL */
#elif defined(TK_HAVE_NEON_T32)
  #define TK__LD4(p) tk__t32x4(p)          /* rebias by one exact multiply */
#endif

/* Load four elements starting at element index k. Packed storage puts two per
 * byte, so the byte offset is k/2; the block loop steps by 8, so k is always
 * even and the halving is exact. */
#if defined(TK__LD4)
  #if TK_ELEMS_PER_BYTE == 2
    #define TK__LD4_AT(p, k) tk__fp4x4_packed((p) + ((k) >> 1))
  #else
    #define TK__LD4_AT(p, k) TK__LD4((p) + (k))
  #endif
#endif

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
    if ((size_t)out_dim * in_dim >= TK_MT_MIN_WORK && tk_num_threads() > 1) {
        tk_gemv_ctx c = { W, x, bias, y, in_dim, act };
        tk_parallel_for(out_dim, gemv_worker, &c);   /* split rows across the pool */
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
    if ((size_t)out_dim * in_dim * (size_t)(n_samples > 0) >= TK_MT_MIN_WORK
        && tk_num_threads() > 1) {
        tk_gemm_ctx c = { W, X, bias, Y, n_samples, out_dim, in_dim, act };
        tk_parallel_for(out_dim, gemm_worker, &c);   /* threads own row ranges */
        return;
    }
    gemm_range(W, X, bias, Y, 0, out_dim, n_samples, out_dim, in_dim, act);
}

/* Quantize a float through the active storage type (round-trip), so the f32
 * API reproduces that type's precision on plain-float inputs. */
static inline float tk_q(float v) { return TK_TO_FLOAT(TK_FROM_FLOAT(v)); }

/* One E8M0 scale per TK_BLOCK elements, chosen from the block's peak magnitude,
 * then the elements are stored divided by it. A short trailing block is scaled
 * on the elements it has. */
void tk_quantize_blocked(const float *restrict src, tk_scalar_t *restrict dst,
                         uint8_t *restrict scales, int n) {
    for (int b0 = 0; b0 < n; b0 += TK_BLOCK) {
        int len = (n - b0 < TK_BLOCK) ? n - b0 : TK_BLOCK;
        float amax = 0.0f;
        for (int i = 0; i < len; i++) {
            float a = src[b0 + i] < 0.0f ? -src[b0 + i] : src[b0 + i];
            if (a > amax) amax = a;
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

void tk_linear_forward_blocked(const tk_scalar_t *restrict W,
                               const uint8_t *restrict W_scales,
                               const tk_scalar_t *restrict x,
                               const uint8_t *restrict x_scales,
                               const float *restrict bias,
                               float *restrict y,
                               int out_dim, int in_dim,
                               tk_activation_t act) {
    int nb = (in_dim + TK_BLOCK - 1) / TK_BLOCK;
    const size_t row = TK_PACKED_BYTES(in_dim);   /* a row never starts mid-byte */
    int o = 0;
    for (; o + 4 <= out_dim; o += 4) {
        float s[4];
        tk__dot4_blocked(W + (size_t)o * row, in_dim, W_scales + (size_t)o * nb, nb,
                         x, x_scales, s);
        for (int k = 0; k < 4; k++) {
            float z = s[k] + (bias ? bias[o + k] : 0.0f);
            y[o + k] = tk_act_scalar(z, act);
        }
    }
    for (; o < out_dim; o++) {
        float z = tk__dot_blocked(W + (size_t)o * row, W_scales + (size_t)o * nb,
                                  x, x_scales, in_dim);
        if (bias) z += bias[o];
        y[o] = tk_act_scalar(z, act);
    }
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
    if ((size_t)out_dim * in_dim >= TK_MT_MIN_WORK && tk_num_threads() > 1) {
        float *xq = (float *)malloc((size_t)in_dim * sizeof(float));
        if (xq) {
            for (int i = 0; i < in_dim; i++) xq[i] = tk_q(x[i]);
            tk_gemv_f32_ctx c = { W, xq, bias, y, in_dim, act };
            tk_parallel_for(out_dim, gemv_f32_worker, &c);
            free(xq);
            return;
        }
    }
    tk_linear_forward_f32_serial(W, x, bias, y, out_dim, in_dim, act);
}

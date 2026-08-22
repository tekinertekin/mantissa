/* Per-dtype vector loaders: narrow storage -> float32x4, one per storage type.
 *
 * INTERNAL header. Not installed, not part of the public API, and it depends on
 * TK_DTYPE already being fixed by config.h. Include it from a .c file, never
 * from an installed header.
 *
 * These live here rather than inside ops.c because `static inline` in a .c file
 * is reachable from exactly one translation unit, which had two consequences
 * worth removing: conv.c could not read narrow weights even though the code to
 * do so already existed, and tests/test_simd.c had to `#include "../src/ops.c"`
 * wholesale in order to reach them. A header fixes both.
 *
 * SCOPE: aarch64 NEON loaders only. The x86 AVX2 8-wide loaders stay in ops.c
 * because they are `static` with per-function target attributes and share a
 * body macro with the kernel that consumes them -- separating those is its own
 * change. The FEAT_BF16 BFMLAL path also stays in ops.c: it is a dot-product
 * kernel, not a loader.
 *
 * Every loader here is bit-identical to its scalar counterpart in dtypes.h, and
 * `make testsimd` is what keeps that true -- all 256 patterns in all four lanes
 * for the byte-wide types, and for tekin32 a 53248-pattern subset of a sweep
 * that was run exhaustively over all 2^32 encodings once out of tree. */
#ifndef MANTISSA_INTERNAL_DTYPE_LOAD_H
#define MANTISSA_INTERNAL_DTYPE_LOAD_H

#include "config.h"
#include "dtypes.h"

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
#endif /* __aarch64__ */

/* The per-dtype vector loader, shared by the flat and block-scaled kernels and
 * by any other kernel needing a narrow read. Defined once so every caller uses
 * the same read. */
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

#endif /* MANTISSA_INTERNAL_DTYPE_LOAD_H */

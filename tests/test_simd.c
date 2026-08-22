/* Vectorised narrow reads must agree with the scalar reads bit-for-bit.
 *
 * This tests the loaders the library actually compiles, not a copy of the
 * arithmetic that could drift from them -- so it includes the same internal
 * header ops.c and conv.c include, rather than re-deriving the reads. It used
 * to `#include "../src/ops.c"` instead, because the loaders were static inline
 * in that translation unit and unreachable any other way; the header removed
 * that need. Build it once per storage type; the body compiles to a skip for
 * types that have no vectorised loader. */
#include "../src/internal/dtype_load.h"
#include "ops.h"

#include <stdio.h>
#include <string.h>

#if defined(TK_HAVE_NEON_FP4)
/* Only sixteen distinct inputs, but the stored byte carries the value in its low
 * nibble, so sweep all 256 byte values to pin the masking too. */
static int check_fp4(void) {
    int bad = 0;
    for (int lane = 0; lane < 4; lane++) {
        for (int v = 0; v < 256; v++) {
            tk_fp4_t buf[4] = {0, 0, 0, 0};
            buf[lane] = (tk_fp4_t)v;
            float got[4];
            vst1q_f32(got, tk__fp4x4(buf));
            for (int k = 0; k < 4; k++) {
                float want = tk_fp4_to_float(buf[k]);
                uint32_t g, w;
                memcpy(&g, &got[k], 4);
                memcpy(&w, &want, 4);
                if (g != w) {
                    if (bad < 5)
                        printf("  FAIL v=%3d lane=%d k=%d: neon=%08x scalar=%08x\n", v, lane, k, g, w);
                    bad++;
                }
            }
        }
    }
    printf("  fp4 NEON read: 1024 patterns checked, %d mismatches\n", bad);
    return bad;
}
#endif

#if defined(TK_HAVE_NEON_F8)
/* Every pattern in every lane: a loader that mishandled one lane, or that
 * worked only for the low byte of the 32-bit load, would pass a single-lane
 * check. */
static int check_f8(void) {
    int bad = 0;
    for (int lane = 0; lane < 4; lane++) {
        for (int v = 0; v < 256; v++) {
            tk_f8_t buf[4] = {0, 0, 0, 0};
            buf[lane] = (tk_f8_t)v;
            float got[4];
            vst1q_f32(got, tk__f8x4(buf));
            for (int k = 0; k < 4; k++) {
                float want = tk_f8_to_float(buf[k]);
                uint32_t g, w;
                memcpy(&g, &got[k], 4);
                memcpy(&w, &want, 4);
                if (g != w) {
                    if (bad < 5)
                        printf("  FAIL v=%3d lane=%d k=%d: neon=%08x scalar=%08x\n", v, lane, k, g, w);
                    bad++;
                }
            }
        }
    }
    printf("  tekin8 NEON read: 1024 patterns checked, %d mismatches\n", bad);
    return bad;
}
#endif


/* Block scaling must never make the dot product's scale factor underflow.
 * tk__dot_blocked multiplies a block's partial sum by scale_w * scale_x, so if
 * a format's scale sits near the 2^-126 clamp that product is zero in float32
 * and every output silently becomes zero -- which is what happened to bfloat16
 * before wide formats stopped being scaled at all. */
static int check_block_scale(void) {
    int bad = 0;
    const float amaxes[] = {1e-8f, 1e-4f, 0.05f, 0.46f, 1.0f, 7.5f, 1e3f, 1e8f};
    for (unsigned t = 0; t < sizeof amaxes / sizeof *amaxes; t++) {
        uint8_t b = tk_e8m0_from_amax(amaxes[t]);
        float sc = tk_e8m0_to_float(b);
        if (!(sc > 0.0f) || sc * sc == 0.0f) {
            printf("  FAIL amax=%g: scale=%g, scale^2 underflows\n", (double)amaxes[t], (double)sc);
            bad++;
            continue;
        }
        if (TK_BLOCK_SCALED && amaxes[t] / sc > TK_MAX_MAG) {
            printf("  FAIL amax=%g: scaled to %g, over TK_MAX_MAG %g\n",
                   (double)amaxes[t], (double)(amaxes[t] / sc), (double)TK_MAX_MAG);
            bad++;
        }
        if (!TK_BLOCK_SCALED && sc != 1.0f) {
            printf("  FAIL wide format should not scale, got %g\n", (double)sc);
            bad++;
        }
    }
    printf("  block scale (%s): %u magnitudes checked, %d bad\n",
           TK_BLOCK_SCALED ? "active" : "no-op for this format",
           (unsigned)(sizeof amaxes / sizeof *amaxes), bad);
    return bad;
}


#if defined(TK_HAVE_NEON_FP4) && TK_ELEMS_PER_BYTE == 2
/* The packed loader must agree with reading the same nibbles one at a time.
 * Both nibble positions in both bytes are swept, so a loader that read only the
 * low nibble, or swapped the pair, fails here. */
static int check_fp4_packed(void) {
    int bad = 0;
    for (int a = 0; a < 256; a++) {
        for (int b = 0; b < 256; b += 17) {          /* stride keeps it quick but covers both nibbles */
            tk_fp4_t buf[2] = {(tk_fp4_t)a, (tk_fp4_t)b};
            float got[4];
            vst1q_f32(got, tk__fp4x4_packed(buf));
            for (int k = 0; k < 4; k++) {
                float want = tk_fp4_to_float(tk_packed_get(buf, k));
                uint32_t g, w;
                memcpy(&g, &got[k], 4);
                memcpy(&w, &want, 4);
                if (g != w) {
                    if (bad < 5)
                        printf("  FAIL bytes=%02x,%02x k=%d: neon=%08x scalar=%08x\n", a, b, k, g, w);
                    bad++;
                }
            }
        }
    }
    printf("  fp4 packed NEON read: %d pairs checked, %d mismatches\n", 256 * 16, bad);
    return bad;
}
#endif

#if defined(TK_HAVE_NEON_T32)
/* tekin32 is 32 bits wide, so a 256-pattern sweep does not exist for it. This
 * walks every one of the 128 exponents -- including 0 (zero and subnormal) and
 * 0x7F (inf/nan), the two encodings the loader's multiply cannot reach and has
 * to select around -- against a mantissa corpus chosen for the carry cases:
 * 0x7FFFFF/0x800000 either side of the 23-bit boundary, 0xFFFFFF where the
 * round-half-to-even tie carries out of the mantissa and into the exponent, and
 * odd/even low bits to pin the tie direction. Both signs, and each pattern in
 * each of the four lanes, so a loader correct only in lane 0 fails here.
 *
 * All 2^32 encodings were also swept once out-of-tree against the scalar read
 * with zero mismatches; that is too slow for every `make testsimd`, so this is
 * the resident subset. */
static int check_t32(void) {
    static const uint32_t mants[] = {
        0u, 1u, 2u, 3u, 0x7FFFFFu, 0x800000u, 0x800001u,
        0xFFFFFEu, 0xFFFFFFu, 0xABCDEFu, 0x555555u, 0xAAAAAAu, 0x000FFFu
    };
    const int nm = (int)(sizeof mants / sizeof *mants);
    int bad = 0, n = 0;
    for (int lane = 0; lane < 4; lane++)
        for (uint32_t sgn = 0; sgn < 2; sgn++)
            for (uint32_t e = 0; e < 128; e++)
                for (int k = 0; k < nm; k++) {
                    tk_t32_t buf[4] = {0, 0, 0, 0};
                    buf[lane] = (sgn << 31) | (e << 24) | mants[k];
                    float got[4];
                    vst1q_f32(got, tk__t32x4(buf));
                    for (int j = 0; j < 4; j++) {
                        float want = tk_t32_to_float(buf[j]);
                        uint32_t g, w;
                        memcpy(&g, &got[j], 4);
                        memcpy(&w, &want, 4);
                        n++;
                        if (g != w) {
                            if (bad < 5)
                                printf("  FAIL v=%08x lane=%d j=%d: neon=%08x scalar=%08x\n",
                                       (unsigned)buf[lane], lane, j, g, w);
                            bad++;
                        }
                    }
                }
    printf("  tekin32 NEON read: %d patterns checked, %d mismatches\n", n, bad);
    return bad;
}
#endif

int main(void) {
    int bad = 0;
    printf("SIMD read equivalence (%s)\n", tk_dtype_name());
    bad += check_block_scale();
#if defined(TK_HAVE_NEON_FP4) && TK_ELEMS_PER_BYTE == 2
    bad += check_fp4_packed();
#endif
#if defined(TK_HAVE_NEON_F8)
    bad += check_f8();
#elif defined(TK_HAVE_NEON_FP4)
    bad += check_fp4();
#elif defined(TK_HAVE_NEON_T32)
    bad += check_t32();
#else
    printf("  no vectorised loader for this storage type -- nothing to check\n");
#endif
    if (bad) {
        printf("FAILED: %d mismatch(es)\n", bad);
        return 1;
    }
    printf("OK\n");
    return 0;
}

/* Dense and convolution layers on Arm SME2, see sme.h and docs/DESIGN.md.
 *
 * SME multiplies matrices as a sum of outer products: FMOPA adds x y^T to a
 * 16x16 tile of accumulators in one instruction (512-bit vectors on the M4). All
 * three products of a dense layer are brought to the form C = A^T B with row-major
 * A and B, where step l takes row l of each:
 *
 *   dW = dZ^T X      rows are samples; nothing to rearrange
 *   dX = dZ W        A is dZ transposed
 *   Z  = X W^T       A and B are X and W transposed
 *
 * Transposing goes through the tiles too: write rows, read columns. Scratch is
 * aligned to a cache line; at malloc's 16 bytes the forward pass took 3x as long.
 * What the unit reads often is also written by it where possible: data fresh from the
 * core's own cache has to be fetched from there first.
 */
#include "sme.h"
#include "activations.h"
#include "pool.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) \
    && __clang_major__ >= 16 && !defined(TK_NO_SME)
#define TK_HAVE_SME 1
#include <arm_sme.h>
#include <sys/sysctl.h>
#else
#define TK_HAVE_SME 0
#endif

#if TK_HAVE_SME

#define TK_SME __arm_locally_streaming __attribute__((target("sme2")))

enum {
    TK_SME_NR = 32,              /* two vectors: a panel is this wide */
    TK_SME_KC = 256,             /* outer products between two stores */
    TK_SME_NC = 256              /* samples per block */
};

/* Whether this CPU has it; MANTISSA_SME=0 turns it off. */
static int have_unit(void) {
    static int state = -1;                        /* a race here is harmless */
    if (state < 0) {
        int has = 0, bits = 0;
        size_t size = sizeof has;
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &has, &size, NULL, 0)) has = 0;
        size = sizeof bits;
        if (sysctlbyname("hw.optional.arm.sme_max_svl_b", &bits, &size, NULL, 0)) bits = 0;
        const char *env = getenv("MANTISSA_SME");
        state = has && bits == 64 && !(env && env[0] == '0');
    }
    return state;
}

/* C[m x n] = A^T B, plus what C holds if `add`. A is k x m, B is k x n, both
 * with rows lda and ldb apart. */
__arm_new("za") TK_SME
static void outer_sum(const float *A, size_t lda, const float *B, size_t ldb,
                      float *C, size_t ldc, size_t m, size_t n, size_t k, int add) {
    const size_t v = svcntw();
    for (size_t i = 0; i < m; i += 2 * v) {
        const svbool_t i0 = svwhilelt_b32_u64(i, m), i1 = svwhilelt_b32_u64(i + v, m);
        const svcount_t ii = svwhilelt_c32_u64(i, m, 2);
        const size_t top = m - i < v ? m - i : v;
        const size_t low = m - i <= v ? 0 : m - i - v < v ? m - i - v : v;
        for (size_t j = 0; j < n; j += 2 * v) {
            const svbool_t j0 = svwhilelt_b32_u64(j, n), j1 = svwhilelt_b32_u64(j + v, n);
            const svcount_t jj = svwhilelt_c32_u64(j, n, 2);
            const int wide = j + v < n;
            float *c0 = C + i * ldc + j, *c1 = c0 + v * ldc;

            svzero_za();
            for (size_t r = 0; add && r < top; r++) {
                svld1_hor_za32(0, (uint32_t)r, j0, c0 + r * ldc);
                if (wide) svld1_hor_za32(1, (uint32_t)r, j1, c0 + r * ldc + v);
            }
            for (size_t r = 0; add && r < low; r++) {
                svld1_hor_za32(2, (uint32_t)r, j0, c1 + r * ldc);
                if (wide) svld1_hor_za32(3, (uint32_t)r, j1, c1 + r * ldc + v);
            }
            const float *a = A + i, *b = B + j;
            for (size_t l = 0; l < k; l++, a += lda, b += ldb) {
                const svfloat32x2_t x = svld1_f32_x2(ii, a), y = svld1_f32_x2(jj, b);
                svmopa_za32_f32_m(0, i0, j0, svget2_f32(x, 0), svget2_f32(y, 0));
                svmopa_za32_f32_m(1, i0, j1, svget2_f32(x, 0), svget2_f32(y, 1));
                svmopa_za32_f32_m(2, i1, j0, svget2_f32(x, 1), svget2_f32(y, 0));
                svmopa_za32_f32_m(3, i1, j1, svget2_f32(x, 1), svget2_f32(y, 1));
            }
            for (size_t r = 0; r < top; r++) {
                svst1_hor_za32(0, (uint32_t)r, j0, c0 + r * ldc);
                if (wide) svst1_hor_za32(1, (uint32_t)r, j1, c0 + r * ldc + v);
            }
            for (size_t r = 0; r < low; r++) {
                svst1_hor_za32(2, (uint32_t)r, j0, c1 + r * ldc);
                if (wide) svst1_hor_za32(3, (uint32_t)r, j1, c1 + r * ldc + v);
            }
        }
    }
}

/* The same for m <= 16: one row of four tiles, where outer_sum would leave the lower two
 * of its four empty. Never adds. */
__arm_new("za") TK_SME
static void outer_sum_low(const float *A, size_t lda, const float *B, size_t ldb,
                          float *C, size_t ldc, size_t m, size_t n, size_t k) {
    const size_t v = svcntw();
    const svbool_t rows = svwhilelt_b32_u64(0, m);
    for (size_t j = 0; j < n; j += 4 * v) {
        const svcount_t cols = svwhilelt_c32_u64(j, n, 4);
        const svbool_t j0 = svwhilelt_b32_u64(j, n), j1 = svwhilelt_b32_u64(j + v, n);
        const svbool_t j2 = svwhilelt_b32_u64(j + 2 * v, n), j3 = svwhilelt_b32_u64(j + 3 * v, n);
        const float *a = A, *b = B + j;
        svzero_za();
        for (size_t l = 0; l < k; l++, a += lda, b += ldb) {
            const svfloat32_t x = svld1_f32(rows, a);
            const svfloat32x4_t y = svld1_f32_x4(cols, b);
            svmopa_za32_f32_m(0, rows, j0, x, svget4_f32(y, 0));
            svmopa_za32_f32_m(1, rows, j1, x, svget4_f32(y, 1));
            svmopa_za32_f32_m(2, rows, j2, x, svget4_f32(y, 2));
            svmopa_za32_f32_m(3, rows, j3, x, svget4_f32(y, 3));
        }
        for (size_t r = 0; r < m; r++) {
            float *c = C + r * ldc + j;
            svst1_hor_za32(0, (uint32_t)r, j0, c);
            if (j + v < n)     svst1_hor_za32(1, (uint32_t)r, j1, c + v);
            if (j + 2 * v < n) svst1_hor_za32(2, (uint32_t)r, j2, c + 2 * v);
            if (j + 3 * v < n) svst1_hor_za32(3, (uint32_t)r, j3, c + 3 * v);
        }
    }
}

/* D[n x m] = S[m x n]^T. If a row of D has room for whole vectors they are stored
 * whole, with something in the rest: see padded_w for why. */
__arm_new("za") TK_SME
static void transpose(const float *S, size_t lds, float *D, size_t ldd,
                      size_t m, size_t n) {
    const size_t v = svcntw();
    for (size_t i = 0; i < m; i += v) {
        const svbool_t all = svptrue_b32();
        const svbool_t rows = ldd >= (m + v - 1) / v * v ? all : svwhilelt_b32_u64(i, m);
        const size_t h = m - i < v ? m - i : v;
        for (size_t j = 0; j < n; j += 4 * v) {
            const svcount_t cols = svwhilelt_c32_u64(j, n, 4);
            const size_t w = n - j < 4 * v ? n - j : 4 * v;
            for (size_t r = 0; r < h; r++) {
                const svfloat32x4_t s = svld1_f32_x4(cols, S + (i + r) * lds + j);
                svwrite_hor_za32_f32_m(0, (uint32_t)r, all, svget4_f32(s, 0));
                svwrite_hor_za32_f32_m(1, (uint32_t)r, all, svget4_f32(s, 1));
                svwrite_hor_za32_f32_m(2, (uint32_t)r, all, svget4_f32(s, 2));
                svwrite_hor_za32_f32_m(3, (uint32_t)r, all, svget4_f32(s, 3));
            }
            float *d = D + j * ldd + i;
            for (size_t c = 0; c < v; c++) {      /* the tile number is an immediate */
                const uint32_t at = (uint32_t)c;
                if (c < w)         svst1_ver_za32(0, at, rows, d + c * ldd);
                if (v + c < w)     svst1_ver_za32(1, at, rows, d + (v + c) * ldd);
                if (2 * v + c < w) svst1_ver_za32(2, at, rows, d + (2 * v + c) * ldd);
                if (3 * v + c < w) svst1_ver_za32(3, at, rows, d + (3 * v + c) * ldd);
            }
        }
    }
}

/* Below this the NEON kernels win: the operands have to travel to the unit and
 * back. Measured with other work in between, see docs/DESIGN.md. The forward pass
 * also transposes two matrices, and with few outputs most of a tile stays empty. */
static int backward_pays(int n, int out_dim, int in_dim) {
    return n > 1 && out_dim > 4 && (size_t)n * out_dim * in_dim >= (size_t)1 << 13;
}
static int forward_pays(int n, int out_dim, int in_dim) {
    return out_dim > 4 && n >= (out_dim >= 16 ? 8 : 32)
        && (size_t)n * out_dim * in_dim >= (size_t)1 << 15;
}

static int least(int a, int b) { return a < b ? a : b; }

static float *scratch(size_t floats) {
    return aligned_alloc(128, (floats * sizeof(float) + 127) / 128 * 128);
}

/* Y holds the products of n samples: add the bias, copy that to Z if asked, activate. */
static void finish(const float *bias, float *Z, float *Y, int n, int out_dim, int act) {
    for (int s = 0; s < n; s++) {
        float *y = Y + (size_t)s * out_dim;
        for (int o = 0; bias && o < out_dim; o++) y[o] += bias[o];
        if (Z) memcpy(Z + (size_t)s * out_dim, y, (size_t)out_dim * sizeof(float));
        tk_activate(y, out_dim, (tk_activation_t)act);
    }
}

/* ---- One sample: y = W x --------------------------------------------------
 *
 * A single x does not repay rearranging W. Its rows are added up where they lie, sixteen
 * at a time and each in four vectors of ZA, so that one instruction takes 256 bytes of
 * weights. The gain is in reading them: the unit gets over 200 GB/s out of the L2 cache,
 * a core 90. */

/* Row r of the sixteen is added up at PLACE(r): tile r / 4, slices r % 4 + 0, 4, 8, 12. */
#define PLACE(r) (uint32_t)((r) % 4 * 4 + (r) / 4)

/* Adds the columns of a tile up to four, and leaves them in slices to + 0, 4, 8, 12 of
 * tile 0. */
#define ACROSS(type, vectors, tile, to) do {                              \
        const vectors a = svread_ver_za32_##type##_vg4(tile, 0),          \
                      b = svread_ver_za32_##type##_vg4(tile, 4),          \
                      c = svread_ver_za32_##type##_vg4(tile, 8),          \
                      d = svread_ver_za32_##type##_vg4(tile, 12);         \
        svwrite_za32_##type##_vg1x4(4 * (to), a);                         \
        svadd_za32_##type##_vg1x4(4 * (to), b);                           \
        svadd_za32_##type##_vg1x4(4 * (to), c);                           \
        svadd_za32_##type##_vg1x4(4 * (to), d);                           \
    } while (0)

/* The sums of the sixteen rows: across every tile, then the same once more for the
 * sixteen vectors this leaves in tile 0, and the last four in the order of the rows. */
#define ROW_SUMS(type, vectors, sums) do {                                \
        ACROSS(type, vectors, 0, 0);                                      \
        ACROSS(type, vectors, 1, 1);                                      \
        ACROSS(type, vectors, 2, 2);                                      \
        ACROSS(type, vectors, 3, 3);                                      \
        ACROSS(type, vectors, 0, 0);                                      \
        const vectors v = svzip_##type##_x4(svread_za32_##type##_vg1x4(0)); \
        const svbool_t all = svptrue_b32();                               \
        sums = svadd_##type##_x(all,                                      \
                   svadd_##type##_x(all, svget4_##type(v, 0), svget4_##type(v, 1)), \
                   svadd_##type##_x(all, svget4_##type(v, 2), svget4_##type(v, 3))); \
    } while (0)

__arm_new("za") TK_SME
static void matvec(const float *W, const float *x, float *y, int rows, int n) {
    for (int r = 0; r < rows; r += 16, W += (size_t)16 * n) {
        const int some = least(16, rows - r);
        svzero_za();
        for (int i = 0; i < n; i += 64) {
            const svcount_t p = svwhilelt_c32_s64(i, n, 4);
            const svfloat32x4_t v = svld1_f32_x4(p, x + i);
            for (int k = 0; k < some; k++)
                svmla_za32_f32_vg1x4(PLACE(k), svld1_f32_x4(p, W + (size_t)k * n + i), v);
        }
        svfloat32_t sums;
        ROW_SUMS(f32, svfloat32x4_t, sums);
        svst1_f32(svwhilelt_b32_s32(0, some), y + r, sums);
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme2,bf16")))
static void matvec_bf16(const uint16_t *W, const uint16_t *x, float *y, int rows, int n) {
    for (int r = 0; r < rows; r += 16, W += (size_t)16 * n) {
        const int some = least(16, rows - r);
        svzero_za();
        for (int i = 0; i < n; i += 128) {
            const svcount_t p = svwhilelt_c16_s64(i, n, 4);
            const svbfloat16x4_t v = svreinterpret_bf16_u16_x4(svld1_u16_x4(p, x + i));
            for (int k = 0; k < some; k++)
                svdot_za32_bf16_vg1x4(PLACE(k), svreinterpret_bf16_u16_x4(
                                          svld1_u16_x4(p, W + (size_t)k * n + i)), v);
        }
        svfloat32_t sums;
        ROW_SUMS(f32, svfloat32x4_t, sums);
        svst1_f32(svwhilelt_b32_s32(0, some), y + r, sums);
    }
}

__arm_new("za") TK_SME
static void matvec_i8(const int8_t *W, const int8_t *x, float *y, int rows, int n) {
    for (int r = 0; r < rows; r += 16, W += (size_t)16 * n) {
        const int some = least(16, rows - r);
        svzero_za();
        for (int i = 0; i < n; i += 256) {
            const svcount_t p = svwhilelt_c8_s64(i, n, 4);
            const svint8x4_t v = svld1_s8_x4(p, x + i);
            for (int k = 0; k < some; k++)
                svdot_za32_s8_vg1x4(PLACE(k), svld1_s8_x4(p, W + (size_t)k * n + i), v);
        }
        svint32_t sums;
        ROW_SUMS(s32, svint32x4_t, sums);
        svst1_f32(svwhilelt_b32_s32(0, some), y + r, svcvt_f32_s32_x(svptrue_b32(), sums));
    }
}

/* From where the NEON kernels take several threads, up to 2 MB. Smaller W are faster here
 * too, but a core that has used the unit runs a quarter slower for the next 25 us, so the
 * program as a whole loses. Beyond the L2 cache several cores read faster, and that is
 * where a network of four or more larger layers ends up. Narrow rows cost more in their
 * sums than in their products. */
static int matvec_pays(int rows, int n, size_t size) {
    const size_t weights = (size_t)rows * n;
    return weights >= (size_t)1 << (size == 1 ? 20 : 18) && weights * size <= (size_t)2 << 20
        && n >= 128 && rows / 8 <= n && have_unit();
}

int tk_sme_matvec_bf16(const uint16_t *W, const uint16_t *x, float *y, int rows, int n) {
    if (!matvec_pays(rows, n, sizeof *W)) return 0;
    matvec_bf16(W, x, y, rows, n);
    return 1;
}

int tk_sme_matvec_i8(const int8_t *W, const int8_t *x, float *y, int rows, int n) {
    /* 127 * 127 * 2^16 < 2^31 */
    if (n > 65536 || !matvec_pays(rows, n, sizeof *W)) return 0;
    matvec_i8(W, x, y, rows, n);
    return 1;
}

int tk_sme_linear_forward(const float *W, const float *X, const float *bias,
                          float *Z, float *Y, int n, int out_dim, int in_dim, int act) {
    if (n == 1 && matvec_pays(out_dim, in_dim, sizeof *W)) {
        matvec(W, X, Y, out_dim, in_dim);
        finish(bias, Z, Y, n, out_dim, act);
        return 1;
    }
    if (!forward_pays(n, out_dim, in_dim) || !have_unit()) return 0;
    const int kc = least(in_dim, TK_SME_KC), nc = least(n, TK_SME_NC);
    float *Xt = scratch((size_t)kc * nc), *Wt = scratch((size_t)kc * TK_SME_NR);
    if (!Xt || !Wt) { free(Xt); free(Wt); return 0; }

    for (int s = 0; s < n; s += nc) {
        const int ns = least(nc, n - s);
        float *Ys = Y + (size_t)s * out_dim;
        for (int k = 0; k < in_dim; k += kc) {
            const int nk = least(kc, in_dim - k);
            transpose(X + (size_t)s * in_dim + k, in_dim, Xt, ns, ns, nk);
            for (int o = 0; o < out_dim; o += TK_SME_NR) {
                const int no = least(TK_SME_NR, out_dim - o);
                transpose(W + (size_t)o * in_dim + k, in_dim, Wt, TK_SME_NR, no, nk);
                outer_sum(Xt, ns, Wt, TK_SME_NR, Ys + o, out_dim, ns, no, nk, k > 0);
            }
        }
    }
    free(Xt);
    free(Wt);
    finish(bias, Z, Y, n, out_dim, act);
    return 1;
}

/* dY where Z is positive, zero elsewhere: relu's part of the chain rule. */
__attribute__((always_inline, target("sme2")))
static inline svfloat32_t relu_back(svfloat32_t z, svfloat32_t dy) __arm_streaming {
    return svsel_f32(svcmple_n_f32(svptrue_b32(), z, 0.0f), svdup_n_f32(0.0f), dy);
}
__attribute__((always_inline, target("sme2")))
static inline svfloat32x4_t relu_back_x4(svfloat32x4_t z, svfloat32x4_t dy) __arm_streaming {
    return svcreate4_f32(relu_back(svget4_f32(z, 0), svget4_f32(dy, 0)),
                         relu_back(svget4_f32(z, 1), svget4_f32(dy, 1)),
                         relu_back(svget4_f32(z, 2), svget4_f32(dy, 2)),
                         relu_back(svget4_f32(z, 3), svget4_f32(dy, 3)));
}

/* dZ = dY relu'(Z) for n samples (Z NULL: dZ is dY itself), and its sum added to db. The
 * sums are kept in ZA: there the unit adds four vectors at the price of one. */
__arm_new("za") TK_SME
static void slope_rows(const float *Z, const float *dY, float *dZ, float *db, int n, int m) {
    for (int o = 0; o < m; o += 4 * (int)svcntw()) {
        const svcount_t p = svwhilelt_c32_s64(o, m, 4);
        svzero_za();
        for (int i = 0; i < n; i++) {
            const size_t at = (size_t)i * m + o;
            svfloat32x4_t d = svld1_f32_x4(p, dY + at);
            if (Z) {
                d = relu_back_x4(svld1_f32_x4(p, Z + at), d);
                svst1_f32_x4(p, dZ + at, d);
            }
            svadd_za32_f32_vg1x4(0, d);
        }
        if (db) {
            svadd_za32_f32_vg1x4(0, svld1_f32_x4(p, db + o));
            svst1_f32_x4(p, db + o, svread_za32_f32_vg1x4(0));
        }
    }
}

int tk_sme_linear_backward(const float *W, const float *X, const float *Z,
                           const float *dY, float *dW, float *db, float *dX,
                           int n, int out_dim, int in_dim, int act, int add) {
    if (!backward_pays(n, out_dim, in_dim) || !have_unit()) return 0;
    const int nc = least(n, TK_SME_NC);
    float *dZt = scratch((size_t)least(out_dim, TK_SME_KC) * TK_SME_NR);
    float *slope = act != TK_ACT_IDENTITY ? scratch((size_t)nc * out_dim) : NULL;
    if (!dZt || (!slope && act != TK_ACT_IDENTITY)) { free(dZt); free(slope); return 0; }
    if (db && !add) memset(db, 0, (size_t)out_dim * sizeof(float));

    for (int s = 0; s < n; s += nc) {
        const int ns = least(nc, n - s);
        const float *dZ = dY + (size_t)s * out_dim;
        const float *z = Z + (size_t)s * out_dim;
        if (slope && act != TK_ACT_RELU) {
            for (int i = 0; i < ns * out_dim; i++)
                slope[i] = dZ[i] * tk_act_grad_scalar(z[i], (tk_activation_t)act);
            dZ = slope;
        }
        if (act == TK_ACT_RELU || db)
            slope_rows(act == TK_ACT_RELU ? z : NULL, dZ, slope, db, ns, out_dim);
        if (slope) dZ = slope;

        outer_sum(dZ, out_dim, X + (size_t)s * in_dim, in_dim, dW, in_dim,
                  out_dim, in_dim, ns, add || s > 0);
        for (int i = 0; dX && i < ns; i += TK_SME_NR) {
            const int ni = least(TK_SME_NR, ns - i);
            for (int o = 0; o < out_dim; o += TK_SME_KC) {
                const int no = least(TK_SME_KC, out_dim - o);
                transpose(dZ + (size_t)i * out_dim + o, out_dim, dZt, ni, ni, no);
                outer_sum(dZt, ni, W + (size_t)o * in_dim, in_dim,
                          dX + (size_t)(s + i) * in_dim, in_dim, ni, in_dim, no, o > 0);
            }
        }
    }
    free(dZt);
    free(slope);
    return 1;
}

/* --- convolution, stride 1 -------------------------------------------------
 *
 * Pixels of one output row that lie side by side see input pixels that lie side by
 * side, for every tap of the kernel. So with the image padded, a run of 16 outputs is
 * a sum over taps of (that tap in 16 or 32 filters) x (16 input pixels), read straight
 * from the image: no im2col.
 *
 * dX is the same operation on dZ with the kernel turned around and its two channel
 * axes swapped. dK, for one kernel position, is a sum over patches of (dZ in all
 * output channels) x (the pixel under that position in all input channels); with the
 * channels moved last both vectors are contiguous. */

typedef struct {
    int in_c, in_h, in_w, out_c, kh, kw, pad;
} conv_shape;

static int out_h(const conv_shape *g) { return g->in_h + 2 * g->pad - g->kh + 1; }
static int out_w(const conv_shape *g) { return g->in_w + 2 * g->pad - g->kw + 1; }
/* The unit is 3 to 6 times slower at storing part of a cache line than all of it. So a
 * padded image is laid out for whole vectors: its own pixels start on a cache line in
 * every row, and the zeros right of one row are also those left of the next. */
static int padded_w(const conv_shape *g) {
    return g->pad ? (g->in_w + g->pad + 15) / 16 * 16 : g->in_w;
}
static int lead(const conv_shape *g) { return g->pad ? 16 - g->pad % 16 : 0; }
/* With room for the lead and for the zeros right of the very last row. */
static size_t padded_size(const conv_shape *g) {
    return (size_t)g->in_c * (g->in_h + 2 * g->pad) * padded_w(g) + lead(g) + g->pad;
}

/* Pixels per run; samples per dK step, fewer once they make up this many patches. */
enum { TK_SME_THREADS = 32 };                    /* at most */
enum { TK_SME_RUN = 16, TK_SME_GROUP = 8, TK_SME_PATCHES = 4096 };

/* Next to nothing is too small. With one output channel only a sixteenth of each tile
 * is used, and a gradient over one or two input channels is then faster on NEON. */
static int conv_pays(const conv_shape *g, int n) {
    const int oh = out_h(g), ow = out_w(g);
    return n > 0 && oh > 0 && ow > 0
        && (size_t)n * g->out_c * oh * ow * g->in_c * g->kh * g->kw >= (size_t)1 << 12;
}
static int conv_grad_pays(const conv_shape *g, int n) {
    return conv_pays(g, n) && (g->out_c > 1 || g->in_c > 2);
}

typedef struct { const float *x; size_t at; int len; } run_of;  /* input, output offset */

/* One image into the middle of P, whose border is zero already. What the last vector
 * of a row writes past the image is zeros on that border. */
TK_SME static void pad_image(float *P, const float *x, const conv_shape *g) {
    const int pw = padded_w(g), v = (int)svcntw();
    const svbool_t all = svptrue_b32();
    P += g->pad;
    for (int c = 0; c < g->in_c; c++) {
        P += (size_t)g->pad * pw;
        for (int i = 0; i < g->in_h; i++, P += pw, x += g->in_w)
            for (int j = 0; j < g->in_w; j += v)
                svst1_f32(all, P + j, svld1_f32(svwhilelt_b32_s32(j, g->in_w), x + j));
        P += (size_t)g->pad * pw;
    }
}

/* Four rows of a tile at once: one by one took 4x as long. */
#define ROWS(tile, r) svread_hor_za32_f32_vg4(tile, (uint32_t)(r))

__attribute__((always_inline, target("sme2")))
static inline void put_row(svbool_t p, svfloat32_t z, float *Z, float *Y, size_t at,
                           int relu) __arm_streaming {
    if (Z) svst1_f32(p, Z + at, z);
    if (relu) z = svsel_f32(svcmple_n_f32(p, z, 0.0f), svdup_n_f32(0.0f), z);
    svst1_f32(p, Y + at, z);
}

/* The next `rows` rows, four at most, of the tiles of two runs: row r goes to[r] beyond
 * where its run stores (the other activations come later). The runs are neighbours in the
 * image, and halves of a cache line cost less when stored one right after the other. */
__attribute__((always_inline, target("sme2")))
static inline void put_rows(svfloat32x4_t a, svbool_t pa, size_t at_a,
                            svfloat32x4_t b, svbool_t pb, size_t at_b, int rows,
                            const size_t *to, float *Z, float *Y, int relu) __arm_streaming {
    put_row(pa, svget4_f32(a, 0), Z, Y, at_a + to[0], relu);
    put_row(pb, svget4_f32(b, 0), Z, Y, at_b + to[0], relu);
    if (rows < 2) return;
    put_row(pa, svget4_f32(a, 1), Z, Y, at_a + to[1], relu);
    put_row(pb, svget4_f32(b, 1), Z, Y, at_b + to[1], relu);
    if (rows < 3) return;
    put_row(pa, svget4_f32(a, 2), Z, Y, at_a + to[2], relu);
    put_row(pb, svget4_f32(b, 2), Z, Y, at_b + to[2], relu);
    if (rows < 4) return;
    put_row(pa, svget4_f32(a, 3), Z, Y, at_a + to[3], relu);
    put_row(pb, svget4_f32(b, 3), Z, Y, at_b + to[3], relu);
}

/* `filters` <= 32 output channels against every run. Kp holds tap k of the filters at
 * Kp + 32 k, tap k reads `off[k]` pixels into a run's input, and filter f stores to[f]
 * from where the run does. Two tiles of channels by two runs, or with 16 channels at most,
 * one by four. */
__arm_new("za") TK_SME
static void conv_runs(const float *Kp, const float *bias, const int *off, int taps,
                      int filters, const run_of *runs, int nruns,
                      float *Z, float *Y, const size_t *to, int relu, int add) {
    const svbool_t all = svptrue_b32();
    const svfloat32_t one = svdup_n_f32(1.0f);
    if (filters > 16) {
        const int low = filters - 16;
        const svbool_t i1 = svwhilelt_b32_s32(0, low);
        const svcount_t ii = svwhilelt_c32_s64(0, filters, 2);
        const svfloat32_t b0 = svld1_f32(bias ? all : svpfalse_b(), bias);
        const svfloat32_t b1 = svld1_f32(bias ? i1 : svpfalse_b(),
                                         bias ? bias + 16 : NULL);
        for (int s = 0; s < nruns; s += 2) {
            const run_of p = runs[s], q = runs[s + 1 < nruns ? s + 1 : s];
            const int two = s + 1 < nruns;
            const svbool_t j0 = svwhilelt_b32_s32(0, p.len);
            const svbool_t j1 = svwhilelt_b32_s32(0, two ? q.len : 0);
            svzero_za();
            svmopa_za32_f32_m(0, all, j0, b0, one);
            svmopa_za32_f32_m(1, all, j1, b0, one);
            svmopa_za32_f32_m(2, i1, j0, b1, one);
            svmopa_za32_f32_m(3, i1, j1, b1, one);
            for (int r = 0; add && r < 16; r++) {
                const float *y = Y + to[r], *y1 = Y + to[16 + r % low];
                svld1_hor_za32(0, (uint32_t)r, j0, y + p.at);
                svld1_hor_za32(1, (uint32_t)r, j1, y + q.at);
                svld1_hor_za32(2, (uint32_t)r, r < low ? j0 : svpfalse_b(), y1 + p.at);
                svld1_hor_za32(3, (uint32_t)r, r < low ? j1 : svpfalse_b(), y1 + q.at);
            }
            for (int k = 0; k < taps; k++) {
                const svfloat32x2_t w = svld1_f32_x2(ii, Kp + (size_t)k * TK_SME_NR);
                const svfloat32_t x0 = svld1_f32(j0, p.x + off[k]);
                const svfloat32_t x1 = svld1_f32(j1, q.x + off[k]);
                svmopa_za32_f32_m(0, all, j0, svget2_f32(w, 0), x0);
                svmopa_za32_f32_m(1, all, j1, svget2_f32(w, 0), x1);
                svmopa_za32_f32_m(2, i1, j0, svget2_f32(w, 1), x0);
                svmopa_za32_f32_m(3, i1, j1, svget2_f32(w, 1), x1);
            }
            for (int r = 0; r < 16; r += 4)
                put_rows(ROWS(0, r), j0, p.at, ROWS(1, r), j1, q.at, 4, to + r, Z, Y, relu);
            for (int r = 0; r < low; r += 4)
                put_rows(ROWS(2, r), j0, p.at, ROWS(3, r), j1, q.at, low - r, to + 16 + r,
                         Z, Y, relu);
        }
        return;
    }
    const svbool_t i0 = svwhilelt_b32_s32(0, filters);
    const svfloat32_t b0 = svld1_f32(bias ? i0 : svpfalse_b(), bias);
    for (int s = 0; s < nruns; s += 4) {
        const int have = least(4, nruns - s);
        const run_of p0 = runs[s], p1 = runs[have > 1 ? s + 1 : s];
        const run_of p2 = runs[have > 2 ? s + 2 : s], p3 = runs[have > 3 ? s + 3 : s];
        const svbool_t j0 = svwhilelt_b32_s32(0, p0.len);
        const svbool_t j1 = svwhilelt_b32_s32(0, have > 1 ? p1.len : 0);
        const svbool_t j2 = svwhilelt_b32_s32(0, have > 2 ? p2.len : 0);
        const svbool_t j3 = svwhilelt_b32_s32(0, have > 3 ? p3.len : 0);
        svzero_za();
        svmopa_za32_f32_m(0, i0, j0, b0, one);
        svmopa_za32_f32_m(1, i0, j1, b0, one);
        svmopa_za32_f32_m(2, i0, j2, b0, one);
        svmopa_za32_f32_m(3, i0, j3, b0, one);
        for (int r = 0; add && r < filters; r++) {
            const float *y = Y + to[r];
            svld1_hor_za32(0, (uint32_t)r, j0, y + p0.at);
            svld1_hor_za32(1, (uint32_t)r, j1, y + p1.at);
            svld1_hor_za32(2, (uint32_t)r, j2, y + p2.at);
            svld1_hor_za32(3, (uint32_t)r, j3, y + p3.at);
        }
        for (int k = 0; k < taps; k++) {
            const svfloat32_t w = svld1_f32(i0, Kp + (size_t)k * TK_SME_NR);
            svmopa_za32_f32_m(0, i0, j0, w, svld1_f32(j0, p0.x + off[k]));
            svmopa_za32_f32_m(1, i0, j1, w, svld1_f32(j1, p1.x + off[k]));
            svmopa_za32_f32_m(2, i0, j2, w, svld1_f32(j2, p2.x + off[k]));
            svmopa_za32_f32_m(3, i0, j3, w, svld1_f32(j3, p3.x + off[k]));
        }
        for (int r = 0; r < filters; r += 4) {
            put_rows(ROWS(0, r), j0, p0.at, ROWS(1, r), j1, p1.at, filters - r, to + r, Z, Y, relu);
            put_rows(ROWS(2, r), j2, p2.at, ROWS(3, r), j3, p3.at, filters - r, to + r, Z, Y, relu);
        }
    }
}

/* Few filters would leave most of a tile's 16 rows empty. Then `fold` rows of the image
 * share it, one below the other: as many as fit and leave no rows over. */
static int fold_of(int filters, int rows) {
    int fold = 16 / least(filters, 16);
    while (rows % fold) fold--;
    return fold;
}

/* What a convolution keeps between samples. A panel holds 32 filters, tap by tap, and
 * their bias after the last tap. The panels and the offsets are only read, so the
 * workers of one call share them; the image and the runs are a worker's own. */
typedef struct {
    float *Kp, *image;           /* panels; padded image or NULL */
    int *off;
    run_of *runs;
    int taps, fold;
    size_t to[TK_SME_NR];        /* see conv_runs */
} conv_plan;

static void plan_free_own(conv_plan *p) { free(p->image); free(p->runs); }
static void plan_free(conv_plan *p) { free(p->Kp); free(p->off); plan_free_own(p); }

static int plan_own(conv_plan *p, const conv_shape *g) {
    p->runs = malloc((size_t)out_h(g) * ((out_w(g) + TK_SME_RUN - 1) / TK_SME_RUN)
                     * sizeof *p->runs);
    p->image = g->pad ? scratch(padded_size(g)) : NULL;
    if (!p->runs || (g->pad && !p->image)) return 0;
    if (g->pad) memset(p->image, 0, padded_size(g) * sizeof(float));
    return 1;
}

/* `turned`: K is laid out for the convolution whose dX this one computes. */
static int plan_make(conv_plan *p, const float *K, const float *bias, const conv_shape *g,
                     int turned) {
    const int ph = g->in_h + 2 * g->pad, pw = padded_w(g);
    const int area = g->kh * g->kw, fold = p->fold = fold_of(g->out_c, out_h(g));
    /* the filter of the next row is the same one a row lower */
    const int seen = area + (fold - 1) * g->kw, taps = p->taps = g->in_c * seen;
    const size_t panel = (size_t)(taps + 1) * TK_SME_NR;
    const size_t panels = (g->out_c + TK_SME_NR - 1) / TK_SME_NR;
    const int own = plan_own(p, g);
    p->Kp = scratch(panels * panel);
    p->off = malloc((size_t)taps * sizeof *p->off);
    if (!own || !p->Kp || !p->off) {
        plan_free(p);
        return 0;
    }
    for (int k = 0; k < taps; k++) {
        const int c = k / seen, y = k % seen / g->kw, x = k % g->kw;
        p->off[k] = (c * ph + y) * pw + x;
    }
    if (fold > 1) memset(p->Kp, 0, panel * sizeof(float));
    for (int o = 0; o < g->out_c; o += TK_SME_NR) {
        const int no = least(TK_SME_NR, g->out_c - o);
        float *P = p->Kp + (size_t)o * (taps + 1);
        float *B = P + (size_t)taps * TK_SME_NR;
        for (int i = 0; i < no * fold; i++) B[i] = bias ? bias[o + i % no] : 0.0f;
        if (!turned && fold == 1) {
            transpose(K + (size_t)o * taps, taps, P, TK_SME_NR, no, taps);
            continue;
        }
        for (int c = 0; c < g->in_c; c++)
            for (int at = 0; at < area; at++) {
                const float *k = turned ? K + ((size_t)c * g->out_c + o + 1) * area - 1 - at
                                        : K + (size_t)c * area + at;
                const size_t next = turned ? area : (size_t)g->in_c * area;
                float *to = P + (size_t)(c * seen + at) * TK_SME_NR;
                for (int r = 0; r < fold; r++, to += (size_t)g->kw * TK_SME_NR + no)
                    for (int i = 0; i < no; i++) to[i] = k[i * next];
            }
    }
    const size_t plane = (size_t)out_h(g) * out_w(g);
    const int each = fold > 1 ? g->out_c : TK_SME_NR;        /* filters before the next row */
    for (int r = 0; r < TK_SME_NR; r++)
        p->to[r] = r % each * plane + (size_t)(r / each) * out_w(g);
    return 1;
}

/* One image. Z may be NULL. */
static void conv_image(const conv_plan *p, const conv_shape *g, const float *x,
                       float *Z, float *Y, int relu) {
    const int oh = out_h(g), ow = out_w(g), pw = padded_w(g), fold = p->fold;
    const size_t plane = (size_t)oh * ow;
    if (g->pad) { pad_image(p->image + lead(g), x, g); x = p->image + lead(g); }
    int nruns = 0;
    for (int i = 0; i < oh; i += fold)
        for (int j = 0; j < ow; j += TK_SME_RUN)
            p->runs[nruns++] = (run_of){ x + (size_t)i * pw + j, (size_t)i * ow + j,
                                         least(TK_SME_RUN, ow - j) };
    for (int o = 0; o < g->out_c; o += TK_SME_NR) {
        const float *P = p->Kp + (size_t)o * (p->taps + 1), *bias = P + (size_t)p->taps * TK_SME_NR;
        conv_runs(P, bias, p->off, p->taps, least(TK_SME_NR, (g->out_c - o) * fold),
                  p->runs, nruns, Z ? Z + o * plane : NULL, Y + o * plane, p->to, relu, 0);
    }
}

typedef struct { float *y; size_t row; int act; } activate_ctx;
static void activate_rows(void *p, int r0, int r1, int worker) {
    (void)worker;
    const activate_ctx *c = p;
    for (int r = r0; r < r1; r++)
        tk_activate(c->y + (size_t)r * c->row, (int)c->row, (tk_activation_t)c->act);
}

typedef struct {
    const conv_shape *g;
    const float *X;
    float *Z, *Y;
    const conv_plan *plans;      /* one per worker */
    int relu;
} images_ctx;

static void conv_images(void *p, int s0, int s1, int worker) {
    const images_ctx *c = p;
    const conv_shape *g = c->g;
    const size_t in = (size_t)g->in_c * g->in_h * g->in_w;
    const size_t out = (size_t)g->out_c * out_h(g) * out_w(g);
    for (int s = s0; s < s1; s++)
        conv_image(&c->plans[worker], g, c->X + s * in,
                   c->Z ? c->Z + s * out : NULL, c->Y + s * out, c->relu);
}

int tk_sme_conv_forward(const float *X, const float *K, const float *bias,
                        float *Z, float *Y, int n, int in_c, int in_h, int in_w,
                        int out_c, int kh, int kw, int stride, int pad, int act,
                        int threads) {
    const conv_shape g = { in_c, in_h, in_w, out_c, kh, kw, pad };
    if (stride != 1 || !conv_pays(&g, n) || !have_unit()) return 0;
    const size_t out = (size_t)out_c * out_h(&g) * out_w(&g);
    conv_plan plans[TK_SME_THREADS];
    int have = 1;
    if (tk_threads_for((size_t)n * out * in_c * kh * kw, 1) == 1) threads = 1;
    threads = least(least(threads, n), TK_SME_THREADS);
    if (!plan_make(&plans[0], K, bias, &g, 0)) return 0;
    for (; have < threads; have++) {
        plans[have] = plans[0];                  /* the same filters and offsets */
        if (!plan_own(&plans[have], &g)) { plan_free_own(&plans[have]); break; }
    }
    images_ctx c = { &g, X, Z, Y, plans, act == TK_ACT_RELU };
    if (have > 1) tk_parallel_for_shared(n, 1, have, conv_images, &c);
    else          conv_images(&c, 0, n, 0);
    while (have > 1) plan_free_own(&plans[--have]);
    plan_free(&plans[0]);
    if (act != TK_ACT_RELU && act != TK_ACT_IDENTITY) {
        activate_ctx a = { Y, out, act };
        tk_parallel_for_n(n, 1, tk_threads_for(n * out * 4, TK_MT_FULL_DENSE),
                          activate_rows, &a);
    }
    return 1;
}

/* 2 to 4 channels, last in D: with a channel of zeros where one is missing, so that
 * four vectors of pixels are four whole vectors of D. */
TK_SME static void weave(const float *S, size_t pixels, float *D, int channels) {
    const svfloat32_t zero = svdup_n_f32(0.0f);
    for (size_t i = 0; i < pixels; i += svcntw()) {
        const svbool_t p = svwhilelt_b32_u64(i, pixels);
        const svfloat32_t a = svld1_f32(p, S + i), b = svld1_f32(p, S + pixels + i);
        const svfloat32_t c = channels > 2 ? svld1_f32(p, S + 2 * pixels + i) : zero;
        const svfloat32_t d = channels > 3 ? svld1_f32(p, S + 3 * pixels + i) : zero;
        svst1_f32_x4(svwhilelt_c32_u64(4 * i, 4 * pixels, 4), D + 4 * i,
                     svzip_f32_x4(svcreate4_f32(a, b, c, d)));
    }
}

/* Channels last, for the gradient: a step takes the pixels of `fold` rows of dZ. */
__arm_new("za") TK_SME
static void fold_rows(const float *dZ, float *D, int channels, int h, int w, int fold) {
    const svbool_t all = svptrue_b32();
    for (int i = 0; i < h; i += fold)
        for (int j = 0; j < w; j += (int)svcntw()) {
            for (int r = 0; r < fold * channels; r++)
                svld1_hor_za32(0, (uint32_t)r, svwhilelt_b32_s32(j, w),
                               dZ + ((size_t)(r % channels) * h + i + r / channels) * w + j);
            for (int c = 0; c < least((int)svcntw(), w - j); c++, D += TK_SME_NR)
                svst1_ver_za32(0, (uint32_t)c, all, D);
        }
}

/* dZ = dY act'(Z) for one image, and its sum per channel added to db. */
__arm_new("za") TK_SME
static void slope_image(const float *Z, const float *dY, float *dZ, float *db,
                        int channels, int plane, int relu) {
    const svbool_t all = svptrue_b32();
    for (int c = 0; c < channels; c++, Z += plane, dY += plane, dZ += plane) {
        svzero_za();
        for (int i = 0; i < plane; i += 4 * (int)svcntw()) {
            const svcount_t p = svwhilelt_c32_s64(i, plane, 4);
            svfloat32x4_t d = svld1_f32_x4(p, dY + i);
            if (relu) d = relu_back_x4(svld1_f32_x4(p, Z + i), d);
            svst1_f32_x4(p, dZ + i, d);
            svadd_za32_f32_vg1x4(0, d);
        }
        const svfloat32x4_t t = svread_za32_f32_vg1x4(0);
        if (db) db[c] += svaddv_f32(all, svadd_f32_x(all,
                             svadd_f32_x(all, svget4_f32(t, 0), svget4_f32(t, 1)),
                             svadd_f32_x(all, svget4_f32(t, 2), svget4_f32(t, 3))));
    }
}

int tk_sme_conv_backward(const float *X, const float *K, const float *Z,
                         const float *dY, float *dK, float *db, float *dX,
                         int n, int in_c, int in_h, int in_w,
                         int out_c, int kh, int kw, int stride, int pad, int act) {
    const conv_shape g = { in_c, in_h, in_w, out_c, kh, kw, pad };
    if (stride != 1 || !conv_grad_pays(&g, n) || !have_unit()) return 0;
    /* dX pads both ways alike. Asked for or not, so that dK does not depend on it. */
    if (kh != kw || pad > kh - 1) return 0;
    const int oh = out_h(&g), ow = out_w(&g), plane = oh * ow;
    const int last = in_c > 1 && in_c < 4 ? 4 : in_c;         /* channels per pixel, see below */
    const int pw = padded_w(&g);
    const int group = least(least(n, TK_SME_GROUP), (TK_SME_PATCHES + plane - 1) / plane);
    const size_t in = (size_t)in_c * in_h * in_w, out = (size_t)out_c * plane;
    const size_t panels = (out_c + TK_SME_NR - 1) / TK_SME_NR;
    const size_t pixels = (size_t)(in_h + 2 * pad) * pw, xl = pixels * last;
    const conv_shape back = { out_c, oh, ow, in_c, kh, kw, kh - 1 - pad };
    /* With the channels last, a kernel row over a pixel is kw * in_c floats side by side,
     * cut into runs of 16. dK is a sum over pixels of (dZ in 32 channels) x (such a run):
     * conv_runs again, with pixels for taps. */
    const int fold = fold_of(out_c, oh), wide = fold * out_c, steps = plane / fold;
    const int cuts = (kw * last + TK_SME_RUN - 1) / TK_SME_RUN, nruns = (kh + fold - 1) * cuts;
    const size_t line = (size_t)nruns * TK_SME_RUN, row = (size_t)cuts * TK_SME_RUN;

    conv_plan plan;
    if (dX && !plan_make(&plan, K, NULL, &back, 1)) return 0;
    float *image = scratch(padded_size(&g)), *dZ = scratch(out);
    const size_t spare = lead(&g) + (size_t)pad * last;     /* as in padded_size */
    float *Xs = scratch(group * xl + spare), *Zl = scratch(group * panels * steps * TK_SME_NR);
    float *D = scratch(wide * line);
    run_of *runs = malloc(nruns * sizeof *runs);
    int *off = malloc((size_t)group * steps * sizeof *off);
    if (!image || !dZ || !Xs || !Zl || !D || !runs || !off) {
        free(image); free(dZ); free(Xs); free(Zl); free(D); free(runs); free(off);
        if (dX) plan_free(&plan);
        return 0;
    }
    float *Xl = Xs + (in_c == 1 ? lead(&g) : 0);        /* one channel is last already */
    memset(image, 0, padded_size(&g) * sizeof(float));
    memset(Xs, 0, (group * xl + spare) * sizeof(float));
    memset(D, 0, wide * line * sizeof(float));
    if (db) memset(db, 0, (size_t)out_c * sizeof(float));
    for (int r = 0; r < nruns; r++)
        runs[r] = (run_of){ Xl + (size_t)(r / cuts) * pw * last + (size_t)(r % cuts) * TK_SME_RUN,
                            (size_t)r * TK_SME_RUN,
                            least(TK_SME_RUN, kw * last - r % cuts * TK_SME_RUN) };
    size_t to[TK_SME_NR];
    for (int r = 0; r < TK_SME_NR; r++) to[r] = r * line;
    for (int s = 0, k = 0; s < group; s++)
        for (int i = 0; i < oh; i += fold)
            for (int j = 0; j < ow; j++) off[k++] = (int)(s * xl) + (i * pw + j) * last;

    for (int s0 = 0; s0 < n; s0 += group) {
        const int ns = least(group, n - s0);
        for (int s = 0; s < ns; s++) {
            const float *z = Z + (s0 + s) * out, *dy = dY + (s0 + s) * out;
            if (act != TK_ACT_RELU && act != TK_ACT_IDENTITY) {
                for (size_t i = 0; i < out; i++)
                    dZ[i] = dy[i] * tk_act_grad_scalar(z[i], (tk_activation_t)act);
                dy = dZ;
            }
            slope_image(z, dy, dZ, db, out_c, plane, act == TK_ACT_RELU);
            if (dX) conv_image(&plan, &back, dZ, NULL, dX + (s0 + s) * in, 0);
            if (fold > 1) fold_rows(dZ, Zl + (size_t)s * TK_SME_NR * steps, out_c, oh, ow, fold);
            else for (int o = 0; o < out_c; o += TK_SME_NR)
                transpose(dZ + (size_t)o * plane, plane,
                          Zl + ((size_t)o * group + (size_t)s * TK_SME_NR) * plane, TK_SME_NR,
                          least(TK_SME_NR, out_c - o), plane);
            const float *x = X + (s0 + s) * in;
            float *P = in_c == 1 ? Xl + s * xl : image + lead(&g);
            if (pad) { pad_image(P, x, &g); x = P; }
            else if (in_c == 1) memcpy(P, x, in * sizeof(float));
            if (last == 4) weave(x, pixels, Xl + s * xl, in_c);
            else if (in_c > 1) transpose(x, pixels, Xl + s * xl, in_c, in_c, pixels);
        }
        for (int o = 0; o < out_c; o += TK_SME_NR)
            conv_runs(Zl + (size_t)o * group * steps, NULL, off, ns * steps,
                      least(TK_SME_NR, wide - o), runs, nruns, NULL, D + o * line, to, 0, 1);
    }
    for (int o = out_c; o < wide; o++) {              /* the folded rows, each moved back up */
        float *restrict sum = D + o % out_c * line;
        const float *restrict part = D + o * line + o / out_c * row;
        for (size_t i = 0; i < kh * row; i++) sum[i] += part[i];
    }
    for (int o = 0; o < out_c; o++)
        for (int i = 0; i < in_c; i++)
            for (int y = 0; y < kh; y++)
                for (int x = 0; x < kw; x++)
                    *dK++ = D[o * line + y * row + (size_t)x * last + i];
    free(image); free(dZ); free(Xs); free(Zl); free(D); free(runs); free(off);
    if (dX) plan_free(&plan);
    return 1;
}

int tk_sme_present(void) { return have_unit(); }
float *tk_sme_scratch(size_t floats) { return scratch(floats); }

void tk_sme_transpose(const float *S, float *D, int m, int n) {
    transpose(S, (size_t)n, D, (size_t)m, (size_t)m, (size_t)n);
}

void tk_sme_matmul(const float *X, int k, const float *X2, int k2, const float *M,
                   float *Y, int n, int m, float *pack) {
    for (int i = 0; i < n; i += TK_SME_NR) {
        const int ni = least(TK_SME_NR, n - i);
        transpose(X + (size_t)i * k, k, pack, TK_SME_NR, ni, k);
        if (k2) transpose(X2 + (size_t)i * k2, k2, pack + (size_t)k * TK_SME_NR, TK_SME_NR, ni, k2);
        if (ni <= 16) outer_sum_low(pack, TK_SME_NR, M, m, Y + (size_t)i * m, m, ni, m, k + k2);
        else outer_sum(pack, TK_SME_NR, M, m, Y + (size_t)i * m, m, ni, m, k + k2, 0);
    }
}

void tk_sme_gradient(const float *dZ, const float *X, float *dW, int width, float *db,
                     int n, int m, int k, int add) {
    if (db && !add) memset(db, 0, (size_t)m * sizeof *db);
    if (db) slope_rows(NULL, dZ, NULL, db, n, m);
    outer_sum(dZ, m, X, k, dW, width, m, k, n, add);
}

#else  /* no SME in this build */

int tk_sme_matvec_bf16(const uint16_t *W, const uint16_t *x, float *y, int rows, int n) {
    (void)W; (void)x; (void)y; (void)rows; (void)n;
    return 0;
}
int tk_sme_matvec_i8(const int8_t *W, const int8_t *x, float *y, int rows, int n) {
    (void)W; (void)x; (void)y; (void)rows; (void)n;
    return 0;
}

int tk_sme_linear_forward(const float *W, const float *X, const float *bias,
                          float *Z, float *Y, int n, int out_dim, int in_dim, int act) {
    (void)W; (void)X; (void)bias; (void)Z; (void)Y;
    (void)n; (void)out_dim; (void)in_dim; (void)act;
    return 0;
}

int tk_sme_linear_backward(const float *W, const float *X, const float *Z,
                           const float *dY, float *dW, float *db, float *dX,
                           int n, int out_dim, int in_dim, int act, int add) {
    (void)W; (void)X; (void)Z; (void)dY; (void)dW; (void)db; (void)dX;
    (void)n; (void)out_dim; (void)in_dim; (void)act; (void)add;
    return 0;
}

int tk_sme_conv_forward(const float *X, const float *K, const float *bias,
                        float *Z, float *Y, int n, int in_c, int in_h, int in_w,
                        int out_c, int kh, int kw, int stride, int pad, int act,
                        int threads) {
    (void)X; (void)K; (void)bias; (void)Z; (void)Y; (void)n; (void)in_c; (void)in_h;
    (void)in_w; (void)out_c; (void)kh; (void)kw; (void)stride; (void)pad; (void)act;
    (void)threads;
    return 0;
}

int tk_sme_conv_backward(const float *X, const float *K, const float *Z,
                         const float *dY, float *dK, float *db, float *dX,
                         int n, int in_c, int in_h, int in_w,
                         int out_c, int kh, int kw, int stride, int pad, int act) {
    (void)X; (void)K; (void)Z; (void)dY; (void)dK; (void)db; (void)dX; (void)n;
    (void)in_c; (void)in_h; (void)in_w; (void)out_c; (void)kh; (void)kw;
    (void)stride; (void)pad; (void)act;
    return 0;
}

int tk_sme_present(void) { return 0; }
float *tk_sme_scratch(size_t floats) { return malloc((floats ? floats : 1) * sizeof(float)); }
void tk_sme_transpose(const float *S, float *D, int m, int n) { (void)S; (void)D; (void)m; (void)n; }
void tk_sme_matmul(const float *X, int k, const float *X2, int k2, const float *M,
                   float *Y, int n, int m, float *pack) {
    (void)X; (void)k; (void)X2; (void)k2; (void)M; (void)Y; (void)n; (void)m; (void)pack;
}
void tk_sme_gradient(const float *dZ, const float *X, float *dW, int width, float *db,
                     int n, int m, int k, int add) {
    (void)dZ; (void)X; (void)dW; (void)width; (void)db; (void)n; (void)m; (void)k; (void)add;
}

#endif

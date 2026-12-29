/* Dense layers on Arm SME2, see sme.h and docs/DESIGN.md.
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
 */
#include "sme.h"
#include "activations.h"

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

/* D[n x m] = S[m x n]^T */
__arm_new("za") TK_SME
static void transpose(const float *S, size_t lds, float *D, size_t ldd,
                      size_t m, size_t n) {
    const size_t v = svcntw();
    for (size_t i = 0; i < m; i += v) {
        const svbool_t rows = svwhilelt_b32_u64(i, m), all = svptrue_b32();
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

/* Below these the NEON kernels win. Measured on an M4, see docs/DESIGN.md: the
 * forward pass has two matrices to transpose first, and with few outputs most of
 * a tile goes unused. The backward pass needs less, more if there is a slope to
 * multiply in. */
static int forward_pays(int n, int out_dim, int in_dim) {
    const size_t macs = (size_t)n * out_dim * in_dim;
    return n >= 8 && out_dim >= 8 && macs >= (out_dim < 16 ? 1u << 18 : 1u << 14);
}
static int backward_pays(int n, int out_dim, int in_dim, int act) {
    const size_t macs = (size_t)n * out_dim * in_dim;
    return out_dim >= 8 && macs >= (act == TK_ACT_IDENTITY ? 1u << 13 : 1u << 15);
}

static int least(int a, int b) { return a < b ? a : b; }

int tk_sme_linear_forward(const float *W, const float *X, const float *bias,
                          float *Z, float *Y, int n, int out_dim, int in_dim, int act) {
    if (!forward_pays(n, out_dim, in_dim) || !have_unit()) return 0;
    const int kc = least(in_dim, TK_SME_KC), nc = least(n, TK_SME_NC);
    _Alignas(128) float Wt[TK_SME_KC * TK_SME_NR];
    float *Xt = aligned_alloc(128, ((size_t)kc * nc * sizeof(float) + 127) / 128 * 128);
    if (!Xt) return 0;

    for (int s = 0; s < n; s += nc) {
        const int ns = least(nc, n - s);
        float *Ys = Y + (size_t)s * out_dim;
        for (int k = 0; k < in_dim; k += kc) {
            const int nk = least(kc, in_dim - k);
            transpose(X + (size_t)s * in_dim + k, in_dim, Xt, ns, ns, nk);
            for (int o = 0; o < out_dim; o += TK_SME_NR) {
                const int no = least(TK_SME_NR, out_dim - o);
                transpose(W + (size_t)o * in_dim + k, in_dim, Wt, no, no, nk);
                outer_sum(Xt, ns, Wt, no, Ys + o, out_dim, ns, no, nk, k > 0);
            }
        }
    }
    free(Xt);

    for (int s = 0; s < n; s++) {
        float *y = Y + (size_t)s * out_dim;
        for (int o = 0; bias && o < out_dim; o++) y[o] += bias[o];
        if (Z) memcpy(Z + (size_t)s * out_dim, y, (size_t)out_dim * sizeof(float));
        tk_activate(y, out_dim, (tk_activation_t)act);
    }
    return 1;
}

int tk_sme_linear_backward(const float *W, const float *X, const float *Z,
                           const float *dY, float *dW, float *db, float *dX,
                           int n, int out_dim, int in_dim, int act) {
    if (!backward_pays(n, out_dim, in_dim, act) || !have_unit()) return 0;
    _Alignas(128) float dZt[TK_SME_KC * TK_SME_NR];
    const int nc = least(n, TK_SME_NC);
    float *slope = NULL;
    if (act != TK_ACT_IDENTITY) {
        slope = malloc((size_t)nc * out_dim * sizeof(float));
        if (!slope) return 0;
    }
    if (db) memset(db, 0, (size_t)out_dim * sizeof(float));

    for (int s = 0; s < n; s += nc) {
        const int ns = least(nc, n - s);
        const float *dZ = dY + (size_t)s * out_dim;
        if (slope) {
            const float *z = Z + (size_t)s * out_dim;
            for (int i = 0; i < ns * out_dim; i++)
                slope[i] = dZ[i] * tk_act_grad_scalar(z[i], (tk_activation_t)act);
            dZ = slope;
        }
        for (int i = 0; db && i < ns; i++)
            for (int o = 0; o < out_dim; o++) db[o] += dZ[(size_t)i * out_dim + o];

        outer_sum(dZ, out_dim, X + (size_t)s * in_dim, in_dim, dW, in_dim,
                  out_dim, in_dim, ns, s > 0);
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
    free(slope);
    return 1;
}

#else  /* no SME in this build */

int tk_sme_linear_forward(const float *W, const float *X, const float *bias,
                          float *Z, float *Y, int n, int out_dim, int in_dim, int act) {
    (void)W; (void)X; (void)bias; (void)Z; (void)Y;
    (void)n; (void)out_dim; (void)in_dim; (void)act;
    return 0;
}

int tk_sme_linear_backward(const float *W, const float *X, const float *Z,
                           const float *dY, float *dW, float *db, float *dX,
                           int n, int out_dim, int in_dim, int act) {
    (void)W; (void)X; (void)Z; (void)dY; (void)dW; (void)db; (void)dX;
    (void)n; (void)out_dim; (void)in_dim; (void)act;
    return 0;
}

#endif

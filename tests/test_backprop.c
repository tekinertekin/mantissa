/* Gradient check for tk_linear_backward: compare the analytic dW/dx against a
 * central finite-difference of the loss. Compiled at float32 (see Makefile
 * `testbp`) because finite differences need the precision. If the analytic
 * backward matches numerical gradients, back-propagation is correct. */
#include <stdio.h>
#include <stdarg.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ops.h"
#include "loss.h"
#include "backprop.h"

enum { OUT = 3, IN = 4 };
static int failures = 0;

static void check_ok(int ok, const char *fmt, ...) {
    va_list ap;
    if (!ok) failures++;
    printf("  [%s] ", ok ? "OK" : "!!");
    va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
    printf("\n");
}

static float forward_loss(const tk_scalar_t *W, const tk_scalar_t *x,
                          const tk_scalar_t *b, const float *t,
                          tk_activation_t act) {
    float z[OUT], y[OUT], dy[OUT];
    tk_linear_forward(W, x, b, z, OUT, IN, TK_ACT_IDENTITY);
    for (int i = 0; i < OUT; i++) y[i] = z[i];
    tk_activate(y, OUT, act);
    return tk_loss(y, t, dy, OUT, TK_LOSS_MSE);
}

static void check_layer(tk_activation_t act, const char *name) {
    tk_scalar_t W[OUT * IN], x[IN], b[OUT];
    float t[OUT] = { 0.2f, -0.5f, 0.8f };
    tk_rng rng = tk_rng_seed(7);
    for (int i = 0; i < OUT * IN; i++) W[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);
    for (int i = 0; i < IN;       i++) x[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);
    for (int i = 0; i < OUT;      i++) b[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);

    /* analytic gradients */
    float z[OUT], y[OUT], dy[OUT], dW[OUT * IN], db[OUT], dx[IN];
    tk_linear_forward(W, x, b, z, OUT, IN, TK_ACT_IDENTITY);
    for (int i = 0; i < OUT; i++) y[i] = z[i];
    tk_activate(y, OUT, act);
    tk_loss(y, t, dy, OUT, TK_LOSS_MSE);
    tk_linear_backward(W, x, z, dy, dW, db, dx, OUT, IN, act);

    /* Robust metric: largest |numeric - analytic| over all components, divided
     * by the gradient's scale. Normalizing per-component would let a near-zero
     * entry's finite-difference noise dominate a false failure. */
    const float h = 1e-3f;
    float max_err = 0.0f, grad_scale = 1e-6f;

    for (int k = 0; k < OUT * IN; k++) {
        float w0 = TK_TO_FLOAT(W[k]);
        W[k] = TK_FROM_FLOAT(w0 + h); float Lp = forward_loss(W, x, b, t, act);
        W[k] = TK_FROM_FLOAT(w0 - h); float Lm = forward_loss(W, x, b, t, act);
        W[k] = TK_FROM_FLOAT(w0);
        float num = (Lp - Lm) / (2.0f * h);
        if (fabsf(num - dW[k]) > max_err)   max_err = fabsf(num - dW[k]);
        if (fabsf(dW[k])       > grad_scale) grad_scale = fabsf(dW[k]);
    }
    for (int k = 0; k < IN; k++) {
        float x0 = TK_TO_FLOAT(x[k]);
        x[k] = TK_FROM_FLOAT(x0 + h); float Lp = forward_loss(W, x, b, t, act);
        x[k] = TK_FROM_FLOAT(x0 - h); float Lm = forward_loss(W, x, b, t, act);
        x[k] = TK_FROM_FLOAT(x0);
        float num = (Lp - Lm) / (2.0f * h);
        if (fabsf(num - dx[k]) > max_err)   max_err = fabsf(num - dx[k]);
        if (fabsf(dx[k])       > grad_scale) grad_scale = fabsf(dx[k]);
    }
    float max_rel = max_err / grad_scale;

    check_ok(max_rel < 1e-2f, "gradcheck %-8s max rel error %.2e", name, max_rel);
}

static void test_sgd_reduces_loss(void) {
    /* SGD must not increase the loss over a few steps. */
    tk_scalar_t W[OUT * IN], x[IN], b[OUT];
    float t[OUT] = { 0.2f, -0.5f, 0.8f };
    tk_rng rng = tk_rng_seed(3);
    for (int i = 0; i < OUT * IN; i++) W[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);
    for (int i = 0; i < IN;       i++) x[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);
    for (int i = 0; i < OUT;      i++) b[i] = TK_FROM_FLOAT(0.0f);
    tk_optim opt = tk_optim_default(0.1f);
    float L0 = forward_loss(W, x, b, t, TK_ACT_TANH), L1 = L0;
    for (int step = 0; step < 50; step++) {
        float z[OUT], y[OUT], dy[OUT], dW[OUT * IN], db[OUT];
        tk_linear_forward(W, x, b, z, OUT, IN, TK_ACT_IDENTITY);
        for (int i = 0; i < OUT; i++) y[i] = z[i];
        tk_activate(y, OUT, TK_ACT_TANH);
        L1 = tk_loss(y, t, dy, OUT, TK_LOSS_MSE);
        tk_linear_backward(W, x, z, dy, dW, db, NULL, OUT, IN, TK_ACT_TANH);
        tk_sgd_step(W, dW, OUT * IN, &opt, &rng);
        tk_sgd_step(b, db, OUT,      &opt, &rng);
    }
    check_ok(L1 < L0, "SGD reduced loss %.4f -> %.4f", L0, L1);
}

static void test_empty_batch(void) {
    /* Empty batch/layer must yield 0, not 0/0 = NaN (guards in tk_loss and
     * tk_train_step_f32). */
    float y1[1] = { 0.5f }, t1[1] = { 0.5f }, g1[1];
    float L = tk_loss(y1, t1, g1, 0, TK_LOSS_MSE);
    check_ok((L == 0.0f) && !isnan(L), "empty-batch loss == 0 (got %g)", (double)L);

    float Wf[4] = { 0 }, xf[4] = { 0 }, tf[1] = { 0 };
    float Ls = tk_train_step_f32(Wf, NULL, xf, tf, 0, 4, TK_ACT_IDENTITY, 0.1f);
    check_ok((Ls == 0.0f) && !isnan(Ls), "empty-layer train_step == 0 (got %g)", (double)Ls);
}

static void test_bce(void) {
    /* BCE: value against the closed form, gradient against central differences,
     * and the eps-clamped extremes staying finite. */
    enum { N = 3 };
    float y[N]  = { 0.3f, 0.7f, 0.9f };
    float t[N]  = { 0.0f, 1.0f, 1.0f };
    float dy[N];
    float L    = tk_loss(y, t, dy, N, TK_LOSS_BCE);
    float want = -(logf(1.0f - 0.3f) + logf(0.7f) + logf(0.9f)) / 3.0f;
    check_ok(fabsf(L - want) < 1e-5f, "BCE loss %.6f (want %.6f)", L, want);

    const float hb = 1e-3f;
    float max_rel = 0.0f, gtmp[N];
    for (int k = 0; k < N; k++) {
        float y0 = y[k];
        y[k] = y0 + hb; float Lp = tk_loss(y, t, gtmp, N, TK_LOSS_BCE);
        y[k] = y0 - hb; float Lm = tk_loss(y, t, gtmp, N, TK_LOSS_BCE);
        y[k] = y0;
        float num = (Lp - Lm) / (2.0f * hb);
        float rel = fabsf(num - dy[k]) / (fabsf(dy[k]) + 1e-6f);
        if (rel > max_rel) max_rel = rel;
    }
    check_ok(max_rel < 1e-2f, "BCE gradcheck max rel error %.2e", max_rel);

    float ye[2] = { 0.0f, 1.0f }, te[2] = { 1.0f, 0.0f }, ge[2];
    float Le = tk_loss(ye, te, ge, 2, TK_LOSS_BCE);
    check_ok(isfinite(Le) && isfinite(ge[0]) && isfinite(ge[1]),
             "BCE extremes stay finite (loss %.3f)", Le);
}

static void test_dropout(void) {
    /* Dropout: rate 0 = identity, rate 1 = all-zero without NaN, backward
     * mirrors the forward mask, and a seed fully determines the mask. */
    enum { N = 64 };
    float y[N], y2[N], dy[N], want0[N]; uint8_t m[N], m2[N];
    tk_rng r = tk_rng_seed(11);
    /* Compute the expected values ONCE and compare against the stored copies:
     * writing the same expression twice lets the compiler FMA-contract one
     * instance and not the other (a 1-ULP mismatch under -ffp-contract=fast,
     * seen with ASAN codegen on arm64). */
    for (int i = 0; i < N; i++) { want0[i] = 1.0f + 0.01f * (float)i; y[i] = want0[i]; }
    tk_dropout_forward(y, m, N, 0.0f, &r);
    int ok = 1;
    for (int i = 0; i < N; i++) ok &= (m[i] == 1) && (y[i] == want0[i]);
    check_ok(ok, "dropout rate=0 is the identity");

    for (int i = 0; i < N; i++) y[i] = 1.0f;
    tk_dropout_forward(y, m, N, 1.0f, &r);
    ok = 1;
    for (int i = 0; i < N; i++) ok &= (y[i] == 0.0f) && !isnan(y[i]);
    check_ok(ok, "dropout rate=1 zeroes without NaN");

    int kept = 0;
    r = tk_rng_seed(42);
    for (int i = 0; i < N; i++) { y[i] = 1.0f; dy[i] = 1.0f; }
    tk_dropout_forward(y, m, N, 0.5f, &r);
    tk_dropout_backward(dy, m, N, 0.5f);
    ok = 1;
    for (int i = 0; i < N; i++) {
        ok &= (y[i] == dy[i]);                          /* fwd/bwd scale identically */
        ok &= m[i] ? (y[i] == 2.0f) : (y[i] == 0.0f);   /* inverted scaling, 1/(1-rate) */
        kept += m[i];
    }
    ok &= kept > 0 && kept < N;
    r = tk_rng_seed(42);
    for (int i = 0; i < N; i++) y2[i] = 1.0f;
    tk_dropout_forward(y2, m2, N, 0.5f, &r);
    for (int i = 0; i < N; i++) ok &= (m[i] == m2[i]);  /* seeded determinism */
    check_ok(ok, "dropout mask/backward consistency (kept %d/%d)", kept, N);
}

static void test_train_epoch_matches_step(void) {
    /* tk_train_epoch_f32 must be bit-identical to per-sample tk_train_step_f32
     * calls: same weights, same bias, matching mean loss. */
    enum { NS = 8, OD = 2, ID = 5 };
    float Wa[OD * ID], Wb[OD * ID], ba[OD], bb[OD], X[NS * ID], T[NS * OD];
    for (int i = 0; i < OD * ID; i++) Wa[i] = Wb[i] = 0.05f * (float)(i % 7 - 3);
    for (int i = 0; i < OD; i++)      ba[i] = bb[i] = 0.01f * (float)i;
    for (int i = 0; i < NS * ID; i++) X[i] = 0.1f * (float)(i % 11 - 5);
    for (int i = 0; i < NS * OD; i++) T[i] = 0.2f * (float)(i % 3);

    float mean = tk_train_epoch_f32(Wa, ba, X, T, NS, OD, ID, TK_ACT_TANH, 0.05f);
    float sum = 0.0f;
    for (int s = 0; s < NS; s++)
        sum += tk_train_step_f32(Wb, bb, X + s * ID, T + s * OD,
                                 OD, ID, TK_ACT_TANH, 0.05f);
    check_ok(memcmp(Wa, Wb, sizeof Wa) == 0 && memcmp(ba, bb, sizeof ba) == 0
          && fabsf(mean - sum / NS) < 1e-6f,
          "train_epoch == per-sample train_step (mean loss %.4f)", mean);
}

static void test_train_epoch_order(void) {
    /* tk_train_epoch_order_f32: (a) NULL order/mistakes reproduces
     * tk_train_epoch_f32 bitwise; (b) an order array is bit-identical to
     * materializing permuted copies of X/targets (the pattern it replaces);
     * (c) the mistake probe changes the count output, never the trajectory.
     * ID=7 (in_dim%4==3) is the unroll-variant shape DESIGN.md flags. */
    enum { NS = 9, OD = 2, ID = 7 };
    const int32_t order[NS] = { 4, 7, 0, 8, 2, 6, 1, 5, 3 };
    float X[NS * ID], T[NS * OD], Xp[NS * ID], Tp[NS * OD];
    float W0[OD * ID], b0[OD];
    for (int i = 0; i < OD * ID; i++) W0[i] = 0.05f * (float)(i % 7 - 3);
    for (int i = 0; i < OD; i++)      b0[i] = 0.01f * (float)i;
    for (int i = 0; i < NS * ID; i++) X[i] = 0.1f * (float)(i % 11 - 5);
    for (int i = 0; i < NS * OD; i++) T[i] = 0.2f * (float)(i % 3 - 1);
    for (int s = 0; s < NS; s++) {              /* copy-based permutation */
        memcpy(Xp + s * ID, X + order[s] * ID, ID * sizeof(float));
        memcpy(Tp + s * OD, T + order[s] * OD, OD * sizeof(float));
    }

    float Wa[OD * ID], Wb[OD * ID], ba[OD], bb[OD];
    memcpy(Wa, W0, sizeof Wa); memcpy(ba, b0, sizeof ba);
    memcpy(Wb, W0, sizeof Wb); memcpy(bb, b0, sizeof bb);
    float la = tk_train_epoch_f32(Wa, ba, X, T, NS, OD, ID, TK_ACT_TANH, 0.05f);
    float lb = tk_train_epoch_order_f32(Wb, bb, X, T, NS, OD, ID,
                                        TK_ACT_TANH, 0.05f, NULL, NULL);
    check_ok(memcmp(Wa, Wb, sizeof Wa) == 0 && memcmp(ba, bb, sizeof ba) == 0
          && la == lb, "epoch_order NULL order == train_epoch (loss %.4f)", lb);

    memcpy(Wa, W0, sizeof Wa); memcpy(ba, b0, sizeof ba);
    memcpy(Wb, W0, sizeof Wb); memcpy(bb, b0, sizeof bb);
    la = tk_train_epoch_f32(Wa, ba, Xp, Tp, NS, OD, ID, TK_ACT_TANH, 0.05f);
    lb = tk_train_epoch_order_f32(Wb, bb, X, T, NS, OD, ID,
                                  TK_ACT_TANH, 0.05f, order, NULL);
    check_ok(memcmp(Wa, Wb, sizeof Wa) == 0 && memcmp(ba, bb, sizeof ba) == 0
          && la == lb, "epoch_order == copy-permuted epoch, bitwise");

    /* (c) mistake probe: identical trajectory and loss, count matches a
     * scripted pre-update sign count using a naive dot. */
    int m = -1, mref = 0;
    memcpy(Wa, Wb, sizeof Wa); memcpy(ba, bb, sizeof ba);   /* post-epoch state */
    for (int s = 0; s < NS; s++) {              /* reference: probe then step */
        const float *x = X + order[s] * ID, *t = T + order[s] * OD;
        for (int o = 0; o < OD; o++) {
            float z = ba[o];
            for (int i = 0; i < ID; i++) z += Wa[o * ID + i] * x[i];
            if (t[o] * z <= 0.0f) mref++;
        }
        tk_train_step_f32(Wa, ba, x, t, OD, ID, TK_ACT_TANH, 0.05f);
    }
    float lc = tk_train_epoch_order_f32(Wb, bb, X, T, NS, OD, ID,
                                        TK_ACT_TANH, 0.05f, order, &m);
    check_ok(memcmp(Wa, Wb, sizeof Wa) == 0 && memcmp(ba, bb, sizeof ba) == 0
          && isfinite(lc) && m == mref,
          "mistake probe: trajectory untouched, count %d == scripted %d", m, mref);
}

/* Scripted C port of the Python reference loop (mantissa-perceptron
 * perceptron.py, rule="perceptron"): naive single-accumulator dot, mistake on
 * target*z <= 0 (zero margin counts), update w += lr*t*x, b += lr*t. */
static int ref_perceptron_epoch(float *W, float *b, const float *X,
                                const float *T, int n, int od, int id,
                                float lr, const int32_t *order) {
    int mist = 0;
    for (int s = 0; s < n; s++) {
        const int k = order ? (int)order[s] : s;
        for (int o = 0; o < od; o++) {
            float z = b ? b[o] : 0.0f;
            for (int i = 0; i < id; i++) z += W[o * id + i] * X[k * id + i];
            if (T[k * od + o] * z <= 0.0f) {
                const float a = lr * T[k * od + o];
                for (int i = 0; i < id; i++) W[o * id + i] += a * X[k * id + i];
                if (b) b[o] += a;
                mist++;
            }
        }
    }
    return mist;
}

static void test_perceptron_epoch(void) {
    /* Rosenblatt rule vs the scripted Python-reference port: bit-identical
     * weight/bias trajectories and equal mistake counts across epochs, with a
     * shuffled order, from the zero init the Python code uses (first sample
     * hits z == 0 exactly -- the tie-counts-as-mistake case). ID=5 leaves a
     * forward tail; a second shape covers ID%4==0 and out_dim>1. */
    enum { NS = 64, ID = 5, OD = 1, EPOCHS = 4 };
    float X[NS * ID], T[NS * OD];
    int32_t order[NS], rev[NS];
    tk_rng rng = tk_rng_seed(19);
    for (int i = 0; i < NS * ID; i++) X[i] = tk_rng_f01(&rng) - 0.5f;
    for (int i = 0; i < NS * OD; i++) T[i] = (tk_rng_u64(&rng) & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < NS; i++) { order[i] = (int32_t)((i * 29 + 7) % NS); rev[i] = NS - 1 - i; }

    float W[OD * ID] = { 0 }, b[OD] = { 0 }, Wr[OD * ID] = { 0 }, br[OD] = { 0 };
    int ok = 1, m = -1, mr = -2;
    for (int e = 0; e < EPOCHS; e++) {
        const int32_t *ord = (e == 0) ? NULL : (e == 1) ? rev : order;
        m  = tk_perceptron_epoch_f32(W, b, X, T, NS, OD, ID, 0.1f, ord);
        mr = ref_perceptron_epoch(Wr, br, X, T, NS, OD, ID, 0.1f, ord);
        ok &= (m == mr) && memcmp(W, Wr, sizeof W) == 0
                        && memcmp(b, br, sizeof b) == 0;
    }
    check_ok(ok && m > 0, "perceptron epoch == scripted reference "
             "(last epoch %d mistakes, bitwise weights)", m);

    /* general dense form: OD2 independent rows, no bias. `order` must be a
     * permutation of THIS block's [0, NS2) — reusing the NS-sized one above
     * indexed past X2/T2 (caught by ASAN). */
    enum { NS2 = 16, ID2 = 8, OD2 = 3 };
    float X2[NS2 * ID2], T2[NS2 * OD2];
    int32_t order2[NS2];
    for (int i = 0; i < NS2 * ID2; i++) X2[i] = tk_rng_f01(&rng) - 0.5f;
    for (int i = 0; i < NS2 * OD2; i++) T2[i] = (tk_rng_u64(&rng) & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < NS2; i++) order2[i] = (int32_t)((i * 5 + 3) % NS2);
    float W2[OD2 * ID2] = { 0 }, W2r[OD2 * ID2] = { 0 };
    int m2  = tk_perceptron_epoch_f32(W2, NULL, X2, T2, NS2, OD2, ID2, 0.5f, order2);
    int m2r = ref_perceptron_epoch(W2r, NULL, X2, T2, NS2, OD2, ID2, 0.5f, order2);
    check_ok(m2 == m2r && memcmp(W2, W2r, sizeof W2) == 0,
             "perceptron epoch out_dim=%d, NULL bias == reference (%d mistakes)",
             OD2, m2);

    /* Novikoff sanity: separable data must reach a zero-mistake epoch */
    enum { NS3 = 32, ID3 = 2 };
    float X3[NS3 * ID3], T3[NS3];
    for (int s = 0; s < NS3; s++) {
        X3[s * 2 + 0] = tk_rng_f01(&rng) - 0.5f;
        X3[s * 2 + 1] = tk_rng_f01(&rng) - 0.5f;
        float margin = X3[s * 2] + X3[s * 2 + 1];
        T3[s] = (margin > 0.0f) ? 1.0f : -1.0f;
        X3[s * 2 + 0] += (margin > 0.0f) ? 0.1f : -0.1f;    /* enforce a gap */
        X3[s * 2 + 1] += (margin > 0.0f) ? 0.1f : -0.1f;
    }
    float W3[ID3] = { 0 }, b3[1] = { 0 };
    int m3 = -1;
    for (int e = 0; e < 200 && m3 != 0; e++)
        m3 = tk_perceptron_epoch_f32(W3, b3, X3, T3, NS3, 1, ID3, 1.0f, NULL);
    check_ok(m3 == 0, "perceptron converges on separable data (Novikoff)");
}

static void test_l1l2(void) {
    /* L1/L2 regularization path of tk_sgd_step (float32 build: write-back is
     * exact, so the update can be checked against the closed form). */
    tk_scalar_t w[2] = { TK_FROM_FLOAT(1.0f), TK_FROM_FLOAT(-1.0f) };
    float g[2] = { 0.1f, 0.0f };
    tk_optim opt = { 0.5f, 0.001f, 0.01f, 0 };
    tk_sgd_step(w, g, 2, &opt, NULL);
    /* w0: g' = 0.1 + 0.01*1  + 0.001*(+1) = 0.111  -> 1 - 0.5*0.111  =  0.9445
     * w1: g' = 0   + 0.01*-1 + 0.001*(-1) = -0.011 -> -1 + 0.5*0.011 = -0.9945 */
    check_ok(fabsf(TK_TO_FLOAT(w[0]) - 0.9445f) < 1e-6f &&
             fabsf(TK_TO_FLOAT(w[1]) + 0.9945f) < 1e-6f,
             "SGD L1+L2 update matches the closed form");
}

/* ---- tk_act_resolve / individually-exported activations match the switch -
 * tk_act_resolve (the function-pointer table) and the named tk_act_* entry
 * points are only ever exercised by bench/benchmark.c's SPEED comparison
 * against tk_act_scalar -- nothing checked that they return the same VALUES.
 * Since tk_act_scalar is the reference every gradient check above already
 * trusts, this closes that gap directly against it. */
static void test_act_resolve(void) {
    printf("\ntk_act_resolve and named activation fns match tk_act_scalar:\n");
    static const float zs[] = { -3.0f, -1.0f, -0.001f, 0.0f, 0.001f, 1.0f, 3.0f };
    int ok = 1;
    for (int a = 0; a < TK_ACT_COUNT; a++) {
        tk_act_fn f = tk_act_resolve((tk_activation_t)a);
        for (unsigned i = 0; i < sizeof(zs) / sizeof(*zs); i++) {
            float want = tk_act_scalar(zs[i], (tk_activation_t)a);
            float got = f(zs[i]);
            if (got != want) {
                ok = 0;
                check_ok(0, "act %d z=%.4f fn-ptr=%.6g scalar=%.6g", a, zs[i], got, want);
            }
        }
    }
    check_ok(ok, "tk_act_resolve(a)(z) == tk_act_scalar(z,a) for all %d activations",
             TK_ACT_COUNT);

    ok = 1;
    for (unsigned i = 0; i < sizeof(zs) / sizeof(*zs); i++) {
        float z = zs[i];
        ok &= (tk_act_identity(z) == tk_act_scalar(z, TK_ACT_IDENTITY));
        ok &= (tk_act_step(z)     == tk_act_scalar(z, TK_ACT_STEP));
        ok &= (tk_act_sign(z)     == tk_act_scalar(z, TK_ACT_SIGN));
        ok &= (tk_act_relu(z)     == tk_act_scalar(z, TK_ACT_RELU));
        ok &= (tk_act_sigmoid(z)  == tk_act_scalar(z, TK_ACT_SIGMOID));
        ok &= (tk_act_tanh(z)     == tk_act_scalar(z, TK_ACT_TANH));
        ok &= (tk_act_gelu(z)     == tk_act_scalar(z, TK_ACT_GELU));
    }
    check_ok(ok, "named tk_act_* functions match tk_act_scalar for the same enum");
}

/* ---- tk_optim_default reads config.h's compiled-in defaults -------------- */
static void test_optim_default(void) {
    printf("\ntk_optim_default reflects config.h defaults:\n");
    tk_optim o = tk_optim_default(0.05f);
    check_ok(o.lr == 0.05f, "lr passed through (%.4f)", o.lr);
    /* All three training flags default OFF in config.h (TK_USE_L1/L2/
     * STOCHASTIC_ROUNDING); this pins that tk_optim_default actually reads
     * them rather than hardcoding fixed values that happen to match today. */
    check_ok(o.l1 == (TK_USE_L1 ? (float)(TK_L1_LAMBDA) : 0.0f),
             "l1 matches TK_USE_L1 (%.6g)", o.l1);
    check_ok(o.l2 == (TK_USE_L2 ? (float)(TK_L2_LAMBDA) : 0.0f),
             "l2 matches TK_USE_L2 (%.6g)", o.l2);
    check_ok(o.stochastic == TK_USE_STOCHASTIC_ROUNDING,
             "stochastic matches TK_USE_STOCHASTIC_ROUNDING (%d)", o.stochastic);
}

/* ---- tk_linear_backward with db == NULL: dW/dx unaffected ---------------- */
static void test_backward_null_db(void) {
    printf("\ntk_linear_backward with db=NULL: dW/dx unaffected:\n");
    tk_scalar_t W[OUT * IN], x[IN];
    float z[OUT], dy[OUT];
    tk_rng rng = tk_rng_seed(606);
    for (int i = 0; i < OUT * IN; i++) W[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);
    for (int i = 0; i < IN; i++)       x[i] = TK_FROM_FLOAT(tk_rng_f01(&rng) - 0.5f);
    for (int i = 0; i < OUT; i++) { z[i] = tk_rng_f01(&rng) - 0.5f; dy[i] = tk_rng_f01(&rng) - 0.5f; }

    float dW_a[OUT * IN], db_a[OUT], dx_a[IN];
    float dW_b[OUT * IN], dx_b[IN];
    tk_linear_backward(W, x, z, dy, dW_a, db_a, dx_a, OUT, IN, TK_ACT_TANH);
    tk_linear_backward(W, x, z, dy, dW_b, NULL,  dx_b, OUT, IN, TK_ACT_TANH);
    check_ok(memcmp(dW_a, dW_b, sizeof dW_a) == 0 && memcmp(dx_a, dx_b, sizeof dx_a) == 0,
             "db=NULL leaves dW/dx bit-identical to the db!=NULL call");
}

static void test_rng_seeds(void) {
    /* First draws over consecutive small seeds should look uniform. */
    enum { N = 4096 };
    double mean = 0; int zero = 0, lowq = 0;
    for (int s = 0; s < N; s++) {
        tk_rng r = tk_rng_seed((uint64_t)s);
        const float u = tk_rng_f01(&r);
        mean += u; zero += u == 0.0f; lowq += u < 0.25f;
    }
    mean /= N;
    check_ok(zero <= 1 && fabs(mean - 0.5) < 0.02 && abs(lowq - N / 4) < 120,
             "first draw over %d small seeds: mean %.3f, %d zeros", N, mean, zero);
}

static void test_bce_logits(void) {
    float z[6] = { 20.0f, -20.0f, 100.0f, -100.0f, 0.7f, -1.3f };
    const float t[6] = { 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f };
    float dz[6], scratch[6];
    float L = tk_bce_logits(z, t, dz, 6);
    check_ok(fabsf(dz[0] * 6 - 1.0f) < 1e-6f && fabsf(dz[1] * 6 + 1.0f) < 1e-6f,
             "bce_logits: confidently wrong outputs keep a full gradient");
    check_ok(isfinite(L) && dz[2] == 0.0f && fabsf(dz[3] * 6 + 1.0f) < 1e-6f,
             "bce_logits: |z| = 100 stays finite (loss %.3f)", L);
    check_ok(fabsf(L - (20 + 20 + 0 + 100 + 0.403186f + 0.241008f) / 6) < 1e-3f,
             "bce_logits: loss matches the closed form");
    float worst = 0.0f;
    for (int k = 4; k < 6; k++) {
        const float h = 1e-2f, z0 = z[k];
        float one[2] = { z0 + h, z0 - h }, tk1[2] = { t[k], t[k] };
        const float Lp = tk_bce_logits(one, tk1, scratch, 1);
        const float Lm = tk_bce_logits(one + 1, tk1, scratch, 1);
        const float e = fabsf((Lp - Lm) / (2 * h) - dz[k] * 6);
        if (e > worst) worst = e;
    }
    check_ok(worst < 1e-3f, "bce_logits gradcheck max error %.2e", worst);
}

static void test_relu_keeps_nan(void) {
    float v[4] = { NAN, -1.0f, 2.0f, -0.0f };
    tk_activate(v, 4, TK_ACT_RELU);
    check_ok(isnan(v[0]) && v[1] == 0.0f && v[2] == 2.0f && !signbit(v[3]),
             "relu: nan stays nan, finite values unchanged");
    check_ok(isnan(tk_act_relu(NAN)) && tk_act_grad_scalar(NAN, TK_ACT_RELU) == 1.0f
             && tk_act_grad_scalar(0.0f, TK_ACT_RELU) == 0.0f,
             "relu: nan passes its gradient on, z == 0 still gives 0");
}

int main(void) {
    printf("Backprop gradient check (float32, central differences):\n");
    check_layer(TK_ACT_TANH,    "tanh");
    check_layer(TK_ACT_SIGMOID, "sigmoid");
    check_layer(TK_ACT_RELU,    "relu");
    check_layer(TK_ACT_GELU,    "gelu");

    test_sgd_reduces_loss();
    test_empty_batch();
    test_bce();
    test_rng_seeds();
    test_bce_logits();
    test_relu_keeps_nan();
    test_dropout();
    test_train_epoch_matches_step();
    test_train_epoch_order();
    test_perceptron_epoch();
    test_l1l2();
    test_act_resolve();
    test_optim_default();
    test_backward_null_db();

    printf("\n%s\n", failures ? "FAILED" : "ALL PASSED");
    return failures ? 1 : 0;
}

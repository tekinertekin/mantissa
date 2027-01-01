/* INT8 dense layers against float32, over shapes around the kernel's 4 rows and 16 and
 * 32 columns. Buffers have their exact size, so a sanitizer sees any access outside. */
#include "int8.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

static void check(int ok, const char *what, double value) {
    printf("  %s %s (%.2e)\n", ok ? "[OK]" : "[!!]", what, value);
    failures += !ok;
}

static float *values(int n, float scale) {
    float *p = malloc((size_t)n * sizeof *p);
    if (!p) abort();
    for (int i = 0; i < n; i++) p[i] = scale * (float)(rand() % 2001 - 1000) / 1000.0f;
    return p;
}

typedef struct { double error; int exact, contained; } outcome;

static outcome run(int rows, int n) {
    outcome r = { 0, 1, 1 };
    float *W = values(rows * n, 1.0f), *x = values(n, 3.0f), *b = values(rows, 1.0f);
    float *scales = malloc(rows * sizeof *scales), *y = malloc(rows * sizeof *y);
    int8_t *code = malloc((size_t)rows * n);
    for (int o = 0; o < rows; o++)                     /* rows of different magnitude */
        for (int i = 0; i < n; i++) W[o * n + i] *= powf(100.0f, (float)(o % 3 - 1));
    tk_int8_quantize(W, code, scales, rows, n);
    tk_int8_linear_forward(code, scales, x, b, y, rows, n, TK_ACT_IDENTITY);

    float top = 0;
    for (int i = 0; i < n; i++) top = fmaxf(top, fabsf(x[i]));
    const double sx = top / 127.0;
    for (int o = 0; o < rows; o++) {
        double want = b[o], q = b[o], nw = 0, nx = 0;
        for (int i = 0; i < n; i++) {
            const double w = W[o * n + i];
            want += w * x[i]; nw += w * w; nx += (double)x[i] * x[i];
            q += scales[o] * code[o * n + i] * sx * round(x[i] / sx);
            if (fabs(w - scales[o] * code[o * n + i]) > 0.5001 * scales[o]) r.exact = 0;
        }
        r.error = fmax(r.error, fabs(y[o] - want) / (sqrt(nw * nx) + 1e-30));
        /* a code half way between two may go either way: allow one step of x per weight */
        if (fabs(y[o] - q) > 1e-5 * sqrt(nw * nx) + 1e-6 + 2 * scales[o] * 127 * sx) r.exact = 0;
    }
    W[(rows - 1) * n] = NAN;                           /* the last row only */
    tk_int8_quantize(W, code, scales, rows, n);
    tk_int8_linear_forward(code, scales, x, NULL, y, rows, n, TK_ACT_IDENTITY);
    for (int o = 0; o < rows; o++) r.contained &= (o == rows - 1) ? isnan(y[o]) : isfinite(y[o]);
    free(W); free(x); free(b); free(scales); free(y); free(code);
    return r;
}

int main(void) {
    static const int rows[] = { 1, 3, 4, 7, 64 }, cols[] = { 1, 15, 16, 31, 33, 100, 1000 };
    double worst = 0;
    int exact = 1, contained = 1;
    printf("int8 dense layers:\n");
    for (size_t i = 0; i < sizeof rows / sizeof *rows; i++)
        for (size_t j = 0; j < sizeof cols / sizeof *cols; j++) {
            const outcome r = run(rows[i], cols[j]);
            worst = fmax(worst, r.error);
            exact &= r.exact;
            contained &= r.contained;
        }
    const outcome large = run(1027, 1221);      /* the matrix unit's path, where there is one */
    worst = fmax(worst, large.error);
    exact &= large.exact;
    contained &= large.contained;
    check(worst < 1e-2, "error against float32, of |w||x|", worst);
    check(exact, "codes are the nearest ones and the sums are right", 0);
    check(contained, "a nan weight stays in its row", 0);

    /* sums past 32 bits: every product at its largest */
    enum { N = 200000 };
    float *W = malloc(N * sizeof *W), scale, y;
    int8_t *code = malloc(N);
    for (int i = 0; i < N; i++) W[i] = -1.0f;
    tk_int8_quantize(W, code, &scale, 1, N);
    tk_int8_linear_forward(code, &scale, W, NULL, &y, 1, N, TK_ACT_IDENTITY);
    check(fabsf(y - N) < 1.0f, "200,000 products of 127 * 127 do not overflow", y);
    for (int i = 0; i < N; i++) W[i] = 0.0f;
    tk_int8_quantize(W, code, &scale, 1, N);
    tk_int8_linear_forward(code, &scale, W, NULL, &y, 1, N, TK_ACT_IDENTITY);
    check(y == 0.0f, "zeros give zero", y);
    free(W); free(code);
    printf(failures ? "\nFAILED\n" : "\nALL PASSED\n");
    return failures != 0;
}

#ifndef MANTISSA_SME_H
#define MANTISSA_SME_H

#include <stddef.h>
#include <stdint.h>

/* Batched float32 dense and convolution layers on the matrix unit of Apple's M4 and
 * later (Arm SME2). One unit serves a whole core cluster and one thread fills it, so
 * these run on the calling thread. */

/* All return 0 without having written anything when the job is not for them: no
 * matrix unit, too small to pay for the trip, or no scratch memory. */
int tk_sme_linear_forward(const float *W, const float *X, const float *bias,
                          float *Z, float *Y, int n, int out_dim, int in_dim, int act);
int tk_sme_linear_backward(const float *W, const float *X, const float *Z,
                           const float *dY, float *dW, float *db, float *dX,
                           int n, int out_dim, int in_dim, int act, int add);

/* y = W x for one sample, in bfloat16 or in bytes; no bias, no activation. */
int tk_sme_matvec_bf16(const uint16_t *W, const uint16_t *x, float *y, int rows, int n);
int tk_sme_matvec_i8(const int8_t *W, const int8_t *x, float *y, int rows, int n);

/* Stride 1 only. Shapes as in conv.h. */
int tk_sme_conv_forward(const float *X, const float *K, const float *bias,
                        float *Z, float *Y, int n, int in_c, int in_h, int in_w,
                        int out_c, int kh, int kw, int stride, int pad, int act,
                        int threads);
int tk_sme_conv_backward(const float *X, const float *K, const float *Z,
                         const float *dY, float *dK, float *db, float *dX,
                         int n, int in_c, int in_h, int in_w,
                         int out_c, int kh, int kw, int stride, int pad, int act);

/* Pieces for rnn.c, which keeps a matrix rearranged over many products. Call the last
 * three only if tk_sme_present(). */
enum { TK_SME_PANEL = 32 };
int tk_sme_present(void);
float *tk_sme_scratch(size_t floats);                /* aligned for the unit; free() it */
void tk_sme_transpose(const float *S, float *D, int m, int n);        /* D[n x m] = S^T */
/* Y[n x m] = [X, X2] M for X[n x k], X2[n x k2] (k2 may be 0) and M[(k + k2) x m]; pack
 * holds TK_SME_PANEL * (k + k2) floats. */
void tk_sme_matmul(const float *X, int k, const float *X2, int k2, const float *M,
                   float *Y, int n, int m, float *pack);
/* dW[m x k] = dZ[n x m]^T X[n x k], the rows of dW `width` apart, and db (or NULL) the sum
 * of dZ over n; both are added to with `add`. */
void tk_sme_gradient(const float *dZ, const float *X, float *dW, int width, float *db,
                     int n, int m, int k, int add);

#endif

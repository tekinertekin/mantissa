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
                           int n, int out_dim, int in_dim, int act);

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
 * two only if tk_sme_present(). */
enum { TK_SME_PANEL = 32 };
int tk_sme_present(void);
float *tk_sme_scratch(size_t floats);                /* aligned for the unit; free() it */
void tk_sme_transpose(const float *S, float *D, int m, int n);        /* D[n x m] = S^T */
/* Y[n x m] = X[n x k] M[k x m]; pack holds TK_SME_PANEL * k floats. */
void tk_sme_matmul(const float *X, const float *M, float *Y, int n, int k, int m,
                   float *pack);

#endif

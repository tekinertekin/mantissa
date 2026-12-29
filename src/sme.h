#ifndef MANTISSA_SME_H
#define MANTISSA_SME_H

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

/* Stride 1 only. Shapes as in conv.h. */
int tk_sme_conv_forward(const float *X, const float *K, const float *bias,
                        float *Z, float *Y, int n, int in_c, int in_h, int in_w,
                        int out_c, int kh, int kw, int stride, int pad, int act);
int tk_sme_conv_backward(const float *X, const float *K, const float *Z,
                         const float *dY, float *dK, float *db, float *dX,
                         int n, int in_c, int in_h, int in_w,
                         int out_c, int kh, int kw, int stride, int pad, int act);

#endif

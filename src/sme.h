#ifndef MANTISSA_SME_H
#define MANTISSA_SME_H

/* Batched float32 dense layers on the matrix unit of Apple's M4 and later (Arm
 * SME2). One unit serves a whole core cluster and one thread fills it, so these
 * run on the calling thread. */

/* Both return 0 without having written anything when the job is not for them: no
 * matrix unit, too small to pay for the trip, or no scratch memory. */
int tk_sme_linear_forward(const float *W, const float *X, const float *bias,
                          float *Z, float *Y, int n, int out_dim, int in_dim, int act);
int tk_sme_linear_backward(const float *W, const float *X, const float *Z,
                           const float *dY, float *dW, float *db, float *dX,
                           int n, int out_dim, int in_dim, int act);

#endif

#ifndef MANTISSA_LINEAR_H
#define MANTISSA_LINEAR_H

/* tk_linear_backward_batch_f32 for a batch that comes in pieces: with `add`, dW and db
 * are added to and not replaced. */
void tk_linear_backward_add(const float *W, const float *X, const float *Z, const float *dY,
                            float *dW, float *db, float *dX,
                            int n, int out_dim, int in_dim, int act, int add);

#endif

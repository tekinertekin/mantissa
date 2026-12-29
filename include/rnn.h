#ifndef MANTISSA_RNN_H
#define MANTISSA_RNN_H

#include <stdint.h>
#include "tk_export.h"

/* The recurrent network of Elman (1990) over a whole sequence, float32, time-major:
 *
 *   in[t] = [x[t], h[t-1]]      h[t] = tanh(in[t] W^T + b)
 *
 *   W : u x (d + u), input weights first       b  : u
 *   X : steps x n x d                          h0 : n x u, the state before step 0
 *   in: steps x n x (d + u)                    H  : steps x n x u
 *
 * `in` is written for the backward pass: the gradient of W and b is one call of
 * tk_linear_backward_batch_f32 on in and dZ with the identity activation. */
TK_API void tk_rnn_forward_f32(const float *W, const float *b, const float *X,
                               const float *h0, float *in, float *H,
                               int steps, int n, int d, int u);

/* Backpropagation through time (Werbos, 1990) from dH = dloss/dh, the part that comes
 * from outside the recurrence. Writes dZ = dloss/dz, steps x n x u, which may be H
 * itself, and dX unless it is NULL. Returns 0 if there was no memory, else 1. */
TK_API int tk_rnn_backward_f32(const float *W, const float *H, const float *dH,
                               float *dZ, float *dX, int steps, int n, int d, int u);

/* Gradient of a table lookup: dW (rows x dim) = 0, then dW[ids[i]] += dY[i] for the n
 * rows of dY. Returns 0 and writes nothing if an id is outside [0, rows), else 1. */
TK_API int tk_embedding_backward_f32(const int32_t *ids, const float *dY, float *dW,
                                     int n, int rows, int dim);

#endif

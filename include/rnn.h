#ifndef MANTISSA_RNN_H
#define MANTISSA_RNN_H

#include <stdint.h>
#include "tk_export.h"

/* The recurrent network of Elman (1990) over a whole sequence, float32, time-major:
 *
 *   h[t] = tanh([x[t], h[t-1]] W^T + b)
 *
 *   W : u x (d + u), input weights first       b  : u
 *   X : steps x n x d                          h0 : n x u, the state before step 0
 *   H : steps x n x u
 *
 * All four functions return 0 if there was no memory for a step's worth of scratch. */
TK_API int tk_rnn_forward_f32(const float *W, const float *b, const float *X,
                              const float *h0, float *H, int steps, int n, int d, int u);

/* Backpropagation through time (Werbos, 1990) from dH = dloss/dh, the part that comes
 * from outside the recurrence. Writes dW, db and, unless it is NULL, dX. */
TK_API int tk_rnn_backward_f32(const float *W, const float *X, const float *h0,
                               const float *H, const float *dH,
                               float *dW, float *db, float *dX,
                               int steps, int n, int d, int u);

/* The gated recurrent unit of Cho et al. (2014, arXiv:1406.1078), with the reset gate
 * applied after the product, as in cuDNN and PyTorch:
 *
 *   r = sigmoid(x W_r^T + b_r + h U_r^T)        z = sigmoid(x W_z^T + b_z + h U_z^T)
 *   m = tanh(x W_m^T + b_m + r (h U_m^T))       h' = (1 - z) m + z h
 *
 *   W : 3u x d, U : 3u x u, b : 3u, the rows in the order r, z, m
 *   X : steps x n x d
 *   S : (steps + 1) x n x u, the states; S[0] is given, S[t+1] follows step t
 *   A : steps x n x 3u, r z m, and M : steps x n x u, h U_m^T: for the backward pass */
TK_API int tk_gru_forward_f32(const float *W, const float *U, const float *b,
                              const float *X, float *S, float *A, float *M,
                              int steps, int n, int d, int u);

/* Backpropagation through time from dH = dloss/dS[1..]. Writes dU and replaces A by the
 * gradient of x W^T + b: one call of tk_linear_backward_batch_f32 on X and A, with the
 * identity activation, gives those of W, b and X. */
TK_API int tk_gru_backward_f32(const float *U, const float *S, const float *dH,
                               float *A, const float *M, float *dU, int steps, int n, int u);

/* Gradient of a table lookup: dW (rows x dim) = 0, then dW[ids[i]] += dY[i] for the n
 * rows of dY. Returns 0 and writes nothing if an id is outside [0, rows), else 1. */
TK_API int tk_embedding_backward_f32(const int32_t *ids, const float *dY, float *dW,
                                     int n, int rows, int dim);

#endif

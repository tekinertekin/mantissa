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

/* The gated recurrent unit of Cho et al. (2014, arXiv:1406.1078), with the reset gate
 * applied after the product, as in cuDNN and PyTorch:
 *
 *   r = sigmoid(x W_r^T + b_r + h U_r^T)        z = sigmoid(x W_z^T + b_z + h U_z^T)
 *   m = tanh(x W_m^T + b_m + r (h U_m^T))       h' = (1 - z) m + z h
 *
 *   W : 3u x d, U : 3u x u, b : 3u, the rows in the order r, z, m
 *   X : steps x n x d
 *   S : (steps + 1) x n x u, the states; S[0] is given, S[t+1] follows step t
 *   A, B : steps x n x 3u, kept for the backward pass */
TK_API void tk_gru_forward_f32(const float *W, const float *U, const float *b,
                               const float *X, float *S, float *A, float *B,
                               int steps, int n, int d, int u);

/* Backpropagation through time from dH = dloss/dS[1..]. Replaces A and B by the
 * gradients of x W^T + b and of h U^T, so that two calls of
 * tk_linear_backward_batch_f32 with the identity activation, on X and A and on
 * S[0..steps-1] and B, give those of the weights. Returns 0 if there was no memory. */
TK_API int tk_gru_backward_f32(const float *U, const float *S, const float *dH,
                               float *A, float *B, int steps, int n, int u);

/* Gradient of a table lookup: dW (rows x dim) = 0, then dW[ids[i]] += dY[i] for the n
 * rows of dY. Returns 0 and writes nothing if an id is outside [0, rows), else 1. */
TK_API int tk_embedding_backward_f32(const int32_t *ids, const float *dY, float *dW,
                                     int n, int rows, int dim);

#endif
